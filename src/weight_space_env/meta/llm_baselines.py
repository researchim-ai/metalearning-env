"""Public-only text-student baselines and bounded cold-start demonstrations."""
import json
import hashlib
import random
import math

from .llm_tasks import public_augmentations
from .blind_choice import BASELINES as CHOICE_BASELINES,choose_action
from . import adaptive_search
from .curation import verified_ids

CURRICULUM_BASELINES = ("easy_first","interleaved","weakest_first")
LLM_BASELINES = (*adaptive_search.BASELINES,*CHOICE_BASELINES,*CURRICULUM_BASELINES,"explore_lora","research_lora","rule_lora","noop","fewshot","fixed_lora","random_data","source_synthesis","active_lora","curated_lora","feedback_lora","atomic_synthesis","distill_lora")


def curriculum_action(obs,name,lr):
    """Match exposure across schedules when budgets permit full practice rounds."""
    if "curriculum" not in obs:
        raise ValueError("Curriculum baselines require backend_options.curriculum")
    bank = obs["curriculum"]["practice_ids"]
    usage = obs["curriculum"]["examples_trained"]
    rounds = {skill:usage[skill]//len(ids) for skill,ids in bank.items()}
    budget = obs["budgets"]
    remaining = budget["gradient_steps_remaining"]
    total = sum(rounds.values())+remaining
    quota = {"direct":(total+1)//2,"two_hop":total//2}
    eligible = [skill for skill in bank if rounds[skill]<quota[skill]]
    if not remaining or not eligible:
        return {"op":"stop"}
    if name=="weakest_first":
        skill = max(eligible,key=lambda k:obs["feedback"]["groups"][k]["content_loss"])
    elif name=="interleaved":
        skill = min(eligible,key=rounds.get)
    else:
        skill = eligible[0]
    ids = bank[skill]
    tokens = sum(obs["training_tokens_per_example"][i] for i in ids)
    if len(ids)>budget["training_examples_remaining"] or tokens>budget["training_tokens_remaining"]:
        return {"op":"stop"}
    return {"op":"train","ids":ids,"lr":lr,"steps":1}


def exploration_recipe(notes,lr):
    """Cover distinct hypotheses before exploiting the best measured one."""
    from .optimizer_rules import DEFAULT_RULE
    proposals=[DEFAULT_RULE,
               [{"op":"momentum","beta":.9},{"op":"sign"}],
               [{"op":"rms","beta":.99,"source":"gradient"},{"op":"momentum","beta":.5}]]
    for proposal in proposals:
        if all(note["rule"]!=proposal for note in notes):
            return {"lr":lr,"rule":proposal}
    return max(notes,key=lambda note:note["delta_ppm"])


def llm_baseline(name,lr=2e-4,steps=2,rule=None):
    if name not in LLM_BASELINES:
        raise ValueError("Unknown LLM student baseline")

    def policy(obs):
        if name in adaptive_search.BASELINES:
            return {"action":adaptive_search.policy(obs,name),"memory":""}
        if name in CHOICE_BASELINES:
            if "comparison" not in obs:
                raise ValueError("Choice baselines require the blind choice task")
            return {"action":choose_action(obs,name),"memory":""}
        if name in ("research_lora","explore_lora"):
            lab=obs.get("research")
            if lab is None:
                raise ValueError("research_lora requires research actions")
            if lab["recalled"] is None:
                return {"action":{"op":"recall"},"memory":""}
            if lab["pending"]:
                arm="rule" if lab["pending"].get("delta_ppm",0)>0 else "adamw"
                return {"action":{"op":"adopt","arm":arm,"publish":True},"memory":""}
            previous=next((x for x in lab["recalled"] if x.get("same_attempt_task")),None)
            if previous:
                arm="rule_lora" if previous["delta_ppm"]>0 else "fixed_lora"
                return llm_baseline(arm,lr=previous["lr"],rule=previous["rule"])(obs)
            if not lab["experiments"] and obs["budgets"]["actions_remaining"]>=2:
                from .optimizer_rules import DEFAULT_RULE
                best=max(lab["recalled"],key=lambda x:x["delta_ppm"],default=None)
                recipe=best if best and best["delta_ppm"]>0 else {"rule":DEFAULT_RULE,"lr":lr}
                if name=="explore_lora":
                    recipe=exploration_recipe(lab["recalled"],lr)
                ids=obs["selected_ids"]
                budget=obs["budgets"]
                n=min(2,budget["gradient_steps_remaining"]//2,budget["training_examples_remaining"]//(2*len(ids)),
                      budget["training_tokens_remaining"]//(2*sum(obs["training_tokens_per_example"][i] for i in ids)))
                if n:
                    return {"action":{"op":"experiment","prediction":"rule","steps":n,
                                      "rule":recipe["rule"],"lr":recipe["lr"]},"memory":""}
        if name=="rule_lora" and "optimizer_rule" not in obs["actions"] and "research" not in obs:
            raise ValueError("rule_lora requires optimizer_rules")
        if name in CURRICULUM_BASELINES:
            return {"action":curriculum_action(obs,name,lr),"memory":""}
        if obs.get("kind")=="blind_optimizer_choice":
            raise ValueError("Use lower_loss, higher_loss, always_a or always_b for blind choice")
        allowed = obs["actions"]["allowed"]
        if name == "distill_lora" and "distill" not in allowed:
            raise ValueError("distill_lora requires distill capability")
        if name == "fewshot" and "context" not in allowed:
            raise ValueError("fewshot requires context capability; use the combined config for that comparison")
        if name == "active_lora" and "label" not in allowed:
            raise ValueError("active_lora requires label capability")
        if name == "curated_lora" and "select" not in allowed:
            raise ValueError("curated_lora requires select capability")
        action = {"op":"stop"}
        mode = obs["model"]["context_mode"]
        if name == "fewshot":
            if mode == "none" and "context" in allowed:
                action = {"op":"context","mode":"source_examples","ids":list(range(len(obs["support"]["examples"])))}
        elif name != "noop":
            budget = obs["budgets"]
            dataset = obs["dataset"]
            verified = verified_ids(obs) if name == "curated_lora" else None
            if name=="distill_lora" and budget["teacher_calls_remaining"]:
                ids=[p["id"] for p in obs["unlabeled_pool"] if p["id"] not in obs["distilled_pool_ids"]]
                if ids:
                    return {"action":{"op":"distill","ids":ids[:budget["teacher_calls_remaining"]]},"memory":""}
            if verified and verified != obs["selected_ids"]:
                action = {"op":"select","ids":verified}
            elif (name == "active_lora" or verified == []) and "label" in allowed and budget["labels_remaining"] and not any(p["origin"] == "label" for p in dataset) and obs["unlabeled_pool"]:
                action = {"op":"label","ids":[row["id"] for row in obs["unlabeled_pool"][:min(4,budget["labels_remaining"])]]}
            elif verified == []:
                action = {"op":"stop"}
            elif name in ("source_synthesis","atomic_synthesis") and not any(p["origin"] == "synthetic" for p in dataset) and "synthesize" in allowed:
                rows = public_augmentations(obs, compose=name=="source_synthesis")[:budget["synthetic_examples_remaining"]]
                if rows:
                    action = {"op":"synthesize","examples":rows}
            else:
                ids = list(obs["selected_ids"])
                if name == "random_data":
                    # Reproducible uniform subset; no access to private answers.
                    ids = list(range(len(dataset)))
                    seed = int.from_bytes(hashlib.sha256(obs["source"].encode()).digest()[:8],"big")
                    random.Random(seed).shuffle(ids)
                    ids = ids[:max(1,len(ids)//2)]
                per_step = sum(obs["training_tokens_per_example"][i] for i in ids)
                count = min(steps or budget["gradient_steps_remaining"],budget["gradient_steps_remaining"],
                    budget["training_examples_remaining"]//len(ids),budget["training_tokens_remaining"]//per_step)
                try:
                    memory = json.loads(obs["trial"]["memory"] or "{}")
                except (ValueError,TypeError):
                    memory = {}
                chosen_lr = lr
                if name == "feedback_lora":
                    chosen_lr = memory.get("lr",lr)
                    if obs["feedback"]["score"] < memory.get("score",obs["feedback"]["score"]):
                        chosen_lr = max(1e-6,chosen_lr/2)
                if count and "train" in allowed:
                    action = {"op":"train","steps":count,"lr":chosen_lr,"optimizer":"adamw","ids":ids}
        if name in ("research_lora","explore_lora") and action["op"]=="train" and obs["diagnostics"].get("optimizer")=="rule":
            action.update(optimizer="rule",rule=obs["diagnostics"]["rule"],lr=obs["diagnostics"]["lr"])
        if name=="rule_lora" and action["op"]=="train":
            from .optimizer_rules import DEFAULT_RULE
            action.update(optimizer="rule",rule=DEFAULT_RULE if rule is None else rule)
        note = json.dumps({"score":obs["feedback"]["score"],"lr":action.get("lr",lr)},separators=(",",":"))
        return {"action":action,"memory":note[:obs["trial"]["memory_chars_limit"]]}
    return policy


def llm_teacher_plan(episode):
    """Select a bounded candidate schedule using feedback only, never finish().

    Offline teacher search has additional compute and is reported as such. It
    supplies a format/behavior warm start, not evidence of meta-learning.
    """
    from .trials import TrialConfig,trial_observation
    if getattr(episode,"search",None):
        branch=episode.clone()
        plan=[]
        while not branch.done:
            action=adaptive_search.policy(branch.snapshot())
            if not branch.step(action)["valid"]:
                raise ValueError("Search teacher produced invalid proposal")
            plan.append(action)
        return {"plan":plan}
    if getattr(episode,"choice",None):
        return {"plan":[llm_baseline("lower_loss")(episode.snapshot())["action"]]}
    rates = episode.options.get("teacher_lrs",[episode.options.get("teacher_lr",2e-4)])
    if not isinstance(rates,list) or not rates or any(type(lr) not in (int,float) or not math.isfinite(lr) or not 1e-6 <= lr <= .01 for lr in rates):
        raise ValueError("teacher_lrs must contain valid student learning rates")
    candidates = [("noop",rates[0])]
    if "context" in episode.config.allowed_ops and not episode.closed_book:
        candidates.append(("fewshot",rates[0]))
    for lr in rates:
        candidates.extend((name,lr) for name in ("fixed_lora","source_synthesis","feedback_lora"))
        if episode.rules:
            candidates.append(("rule_lora",lr))
        if episode.curriculum:
            candidates.extend((name,lr) for name in CURRICULUM_BASELINES)
        if "distill" in episode.config.allowed_ops:
            candidates.append(("distill_lora",lr))
        if episode.family=="knowledge_chain":
            candidates.append(("atomic_synthesis",lr))
        if "label" in episode.config.allowed_ops and episode.config.label_budget:
            candidates.append(("active_lora",lr))
        if "select" in episode.config.allowed_ops:
            candidates.append(("curated_lora",lr))
    recipe=episode.options.get("teacher_recipe")
    if recipe is not None:
        from .rule_search import rule_policy
        if not episode.rules:
            raise ValueError("teacher_recipe requires optimizer_rules")
        discovered=rule_policy(recipe)
        candidates.append(("discovered",recipe["lr"]))
    best, value = [{"op":"stop"}], -float("inf")
    for name,lr in candidates:
        branch, plan = episode.clone(), []
        policy = discovered if name=="discovered" else llm_baseline(name,lr=lr)
        memory = ""
        while not branch.done:
            reply = policy(trial_observation(branch,TrialConfig(episodes=1),0,memory))
            action,memory = reply["action"],reply["memory"]
            event = branch.step(action)
            if not event["valid"]:
                break
            plan.append(action)
        public = branch.snapshot()["feedback"]
        if episode.options.get("teacher_metric","score") == "relative_loss":
            initial = branch.initial_feedback["content_loss"]
            score = (initial-public["content_loss"])/max(initial,.1)-branch.total_cost
        else:
            score = public["score"]-branch.total_cost
        if score > value:
            best,value = plan or [{"op":"stop"}],score
    return {"plan":best}
