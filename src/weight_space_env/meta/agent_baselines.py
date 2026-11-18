"""Public-only finite version-space experiment design; no latent/query access."""
import copy
import json
import math
import random

from .agent_tasks import candidates,default_model,predict

BASELINES = ("agent_random","agent_greedy","agent_information_gain")


def consistent_models(obs):
    spec = obs["task_spec"]
    evidence = [*obs["support"]["observations"],*obs["experiments"]]
    def matches(model,row):
        output = predict(spec,model,row["input"],row["probe_index"])
        return abs(output-row["output"])<1e-6 if type(output) in (int,float) else output == row["output"]
    return [m for m in candidates(spec) if all(matches(m,row) for row in evidence)]


def agent_policy(name="agent_information_gain",seed=0):
    if name not in BASELINES:
        raise ValueError("Unknown agent baseline")
    generator = random.Random(seed)
    def policy(obs):
        spec,budget = obs["task_spec"],obs["budgets"]
        menu = obs["probe_menu"]
        try:
            remembered = json.loads(obs["trial"]["memory"] or "{}")
        except (ValueError,TypeError):
            remembered = {}
        # Memory stores observed facts only. It cannot invent private query labels.
        evidence = [*obs["support"]["observations"],*obs["experiments"]]
        if spec["family"] == "memory_retrieval":
            facts = remembered.get("facts",{}) if isinstance(remembered,dict) else {}
            facts = dict(facts) if isinstance(facts,dict) else {}
            facts.update({row["input"]:row["output"] for row in evidence})
            model = {"values":[facts.get(key,"?") for key in spec["keys"]]}
            useful = [row for row in menu if row["input"] not in facts]
            memory = {"facts":facts}
        else:
            feasible = consistent_models(obs)
            # A previous fitted model is reusable across attempts only if it still
            # explains every currently observed experiment.
            old = remembered.get("model") if isinstance(remembered,dict) else None
            if old in feasible and remembered.get("identified",False):
                feasible = [old]
            model = old if old in feasible else (feasible[0] if feasible else default_model(spec))
            def signature(candidate):
                if spec["family"] == "change_point_bandit":
                    return candidate["after"]
                if spec["family"] == "causal_intervention":
                    return (candidate["a"],candidate["c"])
                if spec["family"] == "preference_learning":
                    row = candidate["weights"]
                    scale = abs(next((w for w in row if w),1))
                    return tuple(w/scale for w in row)
                return json.dumps(candidate,sort_keys=True)
            identified = bool(feasible) and len({signature(m) for m in feasible}) == 1
            useful = []
            for row in menu:
                outcomes = {}
                for candidate in feasible:
                    result = predict(spec,candidate,row["input"],obs["probe_count"])
                    key = json.dumps(result,sort_keys=True)
                    outcomes[key] = outcomes.get(key,0)+1
                entropy = -sum((n/len(feasible))*math.log(n/len(feasible)) for n in outcomes.values()) if feasible else 0.
                if entropy>1e-9 and not identified:
                    useful.append({**row,"entropy":entropy})
            memory = {"model":model,"identified":identified}
        can_probe = "probe" in obs["actions"]["allowed"] and budget["probes_remaining"]>0 and budget["actions_remaining"]>1
        if name == "agent_random" and can_probe:
            action = {"op":"probe","id":generator.choice(menu)["id"]}
        elif name == "agent_greedy" and obs["model"] != model and "deploy" in obs["actions"]["allowed"]:
            action = {"op":"deploy","hypothesis":model}
        elif useful and can_probe:
            choice = max(useful,key=lambda row:row.get("entropy",0.))
            action = {"op":"probe","id":choice["id"]}
        elif obs["model"] != model and "deploy" in obs["actions"]["allowed"]:
            action = {"op":"deploy","hypothesis":model}
        else:
            action = {"op":"stop"}
        note = json.dumps(memory,separators=(",",":"))
        if len(note)>obs["trial"]["memory_chars_limit"]:
            note = ""
        return {"action":copy.deepcopy(action),"memory":note}
    return policy


def teacher_plan(episode):
    from .trials import TrialConfig,trial_observation
    branch,plan,memory = episode.clone(),[],""
    policy,options = agent_policy(),TrialConfig(episodes=1)
    while not branch.done:
        reply = policy(trial_observation(branch,options,0,memory))
        action,memory = reply["action"],reply["memory"]
        event = branch.step(action)
        if not event["valid"]:
            raise RuntimeError("Agent teacher produced an invalid public action: "+str(event["error"]))
        plan.append(action)
    return {"plan":plan}
