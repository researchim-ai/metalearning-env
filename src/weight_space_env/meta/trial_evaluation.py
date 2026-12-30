from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

import torch

from .backends import create_episode, episode_families
from .interactive import LanguageSampler
from .trials import run_trial

PROTOCOL = "cross-episode-meta-eval-v1"


def baseline(name):
    if name in ("harness_source","harness_joint"):
        from .harness import harness_policy,joint_policy
        return joint_policy if name == "harness_joint" else harness_policy
    if name.startswith("agent_"):
        from .agent_baselines import agent_policy
        return agent_policy(name)
    if name == "multitask_baseline":
        from .universal import universal_baseline
        return universal_baseline()
    from .llm_baselines import LLM_BASELINES,llm_baseline
    if name in LLM_BASELINES and name != "noop":
        return llm_baseline(name)
    if name not in ("noop", "adam", "feedback_adam", "sgd", "rms_momentum"):
        raise ValueError("Unknown cross-episode baseline")

    def policy(obs):
        if name=="noop":
            return {"action":{"op":"stop"},"memory":""}
        remaining = min(obs["budgets"]["gradient_steps_remaining"],
            obs["budgets"]["training_examples_remaining"]//len(obs["support"]["inputs"]))
        try:
            memory = json.loads(obs["trial"]["memory"] or "{}")
        except (ValueError, TypeError):
            memory = {}
        lr = memory.get("lr",0.03) if name=="feedback_adam" else 0.03
        current = obs["feedback"]["score"]
        if name=="feedback_adam" and memory.get("attempt")==obs["trial"]["attempt"] and current<memory.get("score",current):
            lr = max(1e-4, lr/2)
        action = {"op":"train","steps":min(4,remaining),"lr":lr,"optimizer":"adam"} if remaining else {"op":"stop"}
        if remaining and name=="sgd":
            action["optimizer"]="sgd"
        if remaining and name=="rms_momentum":
            from .optimizer_rules import DEFAULT_RULE
            if "optimizer_rule" not in obs["actions"]:
                raise ValueError("rms_momentum requires optimizer_rules=true")
            action.update(optimizer="rule",rule=DEFAULT_RULE)
        note = json.dumps({"lr":lr,"score":round(current,5),"attempt":obs["trial"]["attempt"]},separators=(",",":"))
        return {"action":action,"memory":note[:obs["trial"]["memory_chars_limit"]]}
    return policy


def run(config, options, policy_factory, cases=32, splits=("test_id",), seed_start=1000000, visual=False):
    return run_matched(config,{"reference":options},policy_factory,cases,splits,seed_start,visual)["reference"]


def run_matched(config, trials, policy_factory, cases, splits, seed_start, visual):
    """Reuse one immutable prototype per case. Only records survive the case."""
    if cases<1:
        raise ValueError("cases must be positive")
    groups = {name:[] for name in trials}
    families = episode_families(config)
    for split in splits:
        cfg = replace(config,split=split)
        for index in range(cases):
            seed, family = seed_start+index, families[index%len(families)]
            prototype = create_episode(cfg,seed,family)
            for name,options in trials.items():
                records=groups[name]
                result = run_trial(prototype,policy_factory(),options,visual)
                actual = prototype.config
                backend_caps = prototype.backend_caps() if hasattr(prototype,"backend_caps") else {}
                identity = {}
                if actual.backend in ("llm_student", "harness", "continual_harness"):
                    stages = prototype.stages if actual.backend == "continual_harness" else [prototype]
                    payload = json.dumps([asdict(s.task) for s in stages], sort_keys=True).encode()
                    identity = {"task_digest": hashlib.sha256(payload).hexdigest(),
                                "student_digest": prototype.engine.fingerprint}
                records.append({"protocol":PROTOCOL,"case_id":f"{cfg.backend}:{split}:{family}:{seed}:h{cfg.hidden}",
                    **identity,
                    "scenario_digest":prototype.fingerprint,"split":split,"task":family,"seed":seed,
                    "trial_episodes":options.episodes,"budget_caps":{
                        "actions":actual.action_budget*options.episodes,"gradients":actual.gradient_budget*options.episodes,
                        "examples":actual.example_budget*options.episodes,"labels":actual.label_budget*options.episodes,
                        **{"backend/"+k:v*(1 if k in ("context_tokens","dataset_tokens") else options.episodes) for k,v in backend_caps.items()}},
                    "initialization_usage":getattr(prototype,"initialization_usage",{}) if name=="reference" else {}, **result})
    return {name:{"protocol":PROTOCOL,"meta_env":asdict(config),"trial":asdict(options),"records":groups[name]}
            for name,options in trials.items()}


def run_cells(config,options,policy_factory,cells,cases=8,splits=("validation",),seed_start=1000000,visual=False):
    """Uniform evaluation over configured task cells; no adaptive test sampling."""
    from .curriculum import TaskCurriculum,cell_config
    scheduler = TaskCurriculum(config,{"enabled":False,"cells":cells},families=episode_families(config))
    records = []
    seed_groups = {}
    for index,cell in enumerate(scheduler.cells):
        cfg = replace(cell_config(config,cell),families=(cell["family"],))
        if cfg.backend == "policy_repair":
            cfg = replace(cfg,policy_env={**cfg.policy_env,"tasks":(cell["family"],)})
        group = cell.get("seed_group", cell["name"])
        group_index = seed_groups.setdefault(group, len(seed_groups))
        report = run(cfg,options,policy_factory,cases,splits,seed_start+group_index*cases,visual)
        for row in report["records"]:
            row["cell"] = cell["name"]
            for key in ("budget_profile", "noise_profile"):
                if key in cell:
                    row[key] = cell[key]
            if "budget_profile" in cell or "noise_profile" in cell:
                row["case_id"] += ":cell:"+cell["name"]
        records.extend(report["records"])
    return {"protocol":PROTOCOL,"meta_env":asdict(config),"trial":asdict(options),
            "evaluation_cells":scheduler.cells,"records":records}


def compare(left,right):
    a,b={r["case_id"]:r for r in left},{r["case_id"]:r for r in right}
    if not a or a.keys()!=b.keys() or len(a)!=len(left) or len(b)!=len(right):
        raise ValueError("Cross-episode comparisons need identical unique case IDs")
    differences={k:[] for k in ("meta_return","weighted_query_auc","last_query_score","adaptation_gain")}
    if all("weighted_retention_penalty" in r for r in (*left,*right)):
        differences["weighted_retention_penalty"] = []
    for metric in ("last_direct_score","last_direct_gain","last_direct_exact_match",
                   "last_two_hop_score","last_two_hop_gain","last_two_hop_exact_match","last_query_exact_match","weighted_exact_match_auc","last_mean_forgetting","last_backward_transfer","last_task_coverage"):
        present = [metric in r for r in (*left,*right)]
        if any(present):
            differences[metric] = []
    for key in sorted(a):
        if any(a[key][k]!=b[key][k] for k in ("protocol","scenario_digest","budget_caps","trial_episodes")):
            raise ValueError("Trial tasks, initial states or resource caps do not match")
        defaults = {"objective":"last","reward_mode":"score_gain","accuracy_weight":0.,"loss_floor":0.1,"cost_weight":1.,
                    "retention_weight":0.,"retention_tolerance":.02}
        signature = lambda row:tuple(row.get("trial_config",{}).get(k,v) for k,v in defaults.items())
        if signature(a[key]) != signature(b[key]):
            raise ValueError("Trial reward/objective settings do not match")
        for metric in differences:
            if (metric in a[key]) != (metric in b[key]):
                raise ValueError("Optional metrics must match for each paired case")
        for row in (a[key],b[key]):
            available = [k for k in differences if k in row]
            if row["protocol"]!=PROTOCOL or not all(math.isfinite(row[k]) for k in (*available,"cost","weighted_query_gain")):
                raise ValueError("Invalid cross-episode metrics")
            utility = row.get("weighted_utility_gain",row["weighted_query_gain"])
            cost_weight = row.get("trial_config",{}).get("cost_weight",1.)
            penalty = row.get("weighted_retention_penalty",0.)
            if not math.isfinite(penalty) or penalty < 0 or not math.isfinite(utility) or abs(row["meta_return"]-(utility-cost_weight*row["cost"]-penalty))>1e-6:
                raise ValueError("Invalid trial cost accounting")
            for used,cap in (("actions_used","actions"),("gradient_steps","gradients"),("gradient_examples","examples"),("labels_used","labels")):
                if row[used]>row["budget_caps"][cap]:
                    raise ValueError("Trial exceeded declared resources")
            for used,value in row.get("backend_usage",{}).items():
                cap = row["budget_caps"].get("backend/"+used)
                if cap is not None and (value<0 or value>cap):
                    raise ValueError("Trial exceeded backend resources")
        for metric in differences:
            if metric in a[key]:
                differences[metric].append(b[key][metric]-a[key][metric])
    result={"cases":len(a)}
    for metric,values in differences.items():
        x=torch.tensor(values,dtype=torch.float64)
        result[metric]={"cases":len(values),"mean_paired_difference":x.mean().item(),
            "ci95_half_width":1.96*x.std().item()/len(x)**0.5 if len(x)>1 else None}
    return result


def write_run(report, output):
    path=Path(output)
    path.mkdir(parents=True,exist_ok=True)
    (path/"episodes.jsonl").write_text("\n".join(json.dumps(r) for r in report["records"])+"\n")
    groups={}
    for row in report["records"]:
        groups.setdefault(row["split"]+"/"+row["task"]+("/"+row["cell"] if "cell" in row else ""),[]).append(row)
    summaries={}
    for group,rows in groups.items():
        summaries[group]={key:sum(r[key] for r in rows)/len(rows)
            for key in ("meta_return","weighted_query_auc","last_query_score","adaptation_gain","cost")}
        summaries[group]["cases"]=len(rows)
        summaries[group]["query_scores_by_attempt"]=[sum(r["episodes"][i]["final_query"]["score"] for r in rows)/len(rows)
                                                    for i in range(rows[0]["trial_episodes"])]
        if all("exact_match" in episode["final_query"] for r in rows for episode in r["episodes"]):
            summaries[group]["exact_match_by_attempt"] = [sum(r["episodes"][i]["final_query"]["exact_match"] for r in rows)/len(rows)
                                                        for i in range(rows[0]["trial_episodes"])]
        if all("weighted_retention_penalty" in r for r in rows):
            summaries[group]["mean_retention_penalty"] = sum(r["weighted_retention_penalty"] for r in rows)/len(rows)
        if all("retention" in r["episodes"][-1] for r in rows):
            summaries[group]["mean_last_retention_content_loss_change"] = sum(
                r["episodes"][-1]["retention"]["final"]["content_loss"]-r["episodes"][-1]["retention"]["initial"]["content_loss"] for r in rows)/len(rows)
        if any(r.get("backend_usage") for r in rows):
            summaries[group]["mean_backend_usage"] = {key:sum(r.get("backend_usage",{}).get(key,0) for r in rows)/len(rows)
                for key in {k for r in rows for k in r.get("backend_usage",{})}}
    from .scorecard import scorecard
    from .config import MetaConfig
    balanced = scorecard(report["records"], episode_families(MetaConfig(**report["meta_env"])),
                         [c["name"] for c in report.get("evaluation_cells", [])])
    (path/"scorecard.json").write_text(json.dumps(balanced, indent=2)+"\n")
    faults = {}
    for row in report["records"]:
        repair = row["episodes"][-1].get("repair")
        if repair:
            faults.setdefault(repair["fault"], []).append(row)
    if faults:
        by_fault = {fault:scorecard(rows) for fault,rows in faults.items()}
        (path/"repair_scorecards.json").write_text(json.dumps(by_fault,indent=2)+"\n")
    for axis in ("budget", "noise"):
        key = axis+"_profile"
        profiles = sorted({r[key] for r in report["records"] if key in r})
        if not profiles:
            continue
        profile_scores = {profile: scorecard([r for r in report["records"] if r.get(key) == profile],
                         episode_families(MetaConfig(**report["meta_env"])),
                         [c["name"] for c in report.get("evaluation_cells", []) if c.get(key) == profile])
                         for profile in profiles}
        (path/(axis+"_scorecards.json")).write_text(json.dumps(profile_scores, indent=2)+"\n")
    (path/"summary.json").write_text(json.dumps({**{k:v for k,v in report.items() if k!="records"},"summaries":summaries},indent=2)+"\n")
