"""Cross each task with every initialization scale, sharing only within-task candidates."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean

from weight_space_env.meta.adaptive_search import BASELINES
from weight_space_env.meta.backends import create_episode
from weight_space_env.meta.config import meta_config
from weight_space_env.meta.llm_baselines import llm_baseline
from weight_space_env.meta.trials import trial_config,run_trial


def fixed_commit(rate):
    """Match the search budget while ignoring all measurements."""
    def policy(obs):
        if "commit" in obs["actions"]["allowed"]:
            action={"op":"commit","id":1 if rate==1600 else 2}
        else:
            step=1600 if len(obs["candidates"])==1 else (800 if rate==1600 else rate)
            action={"op":"propose","method":"rms","rate":step}
        return {"action":action,"memory":""}
    return policy


RATES={"always_800":800,"always_1600":1600,"always_2400":2400}


def summarize(rows,scales):
    groups={}
    for row in rows:
        group=groups.setdefault(row["seed"],{})
        if row["scale"] in group:
            raise ValueError("Duplicate scale")
        group[row["scale"]]=row
    for group in groups.values():
        if set(group)!=set(scales) or len({r["task_digest"] for r in group.values()})!=1:
            raise ValueError("Unmatched task or missing scale")
    def scores(items):
        return {name:mean(r["runs"][name]["return"] for r in items) for name in rows[0]["runs"]}
    overall=scores(rows)
    fixed=("fixed_search","fixed_high_rate","keep_adamw")
    ceiling=mean(max(r["runs"][n]["return"] for n in fixed) for r in rows)
    best=max(overall[n] for n in fixed)
    def switched(group):
        deltas=[r["runs"]["fixed_high_rate"]["return"]-r["runs"]["fixed_search"]["return"] for r in group.values()]
        return min(deltas)<0<max(deltas)
    single=("keep_adamw",*RATES)
    best_rate=max(single,key=overall.get)
    def different_winners(group):
        # Ties count as compatible with any shared maximizing constant.
        compatible=set(single)
        for row in group.values():
            top=max(row["runs"][name]["return"] for name in single)
            compatible.intersection_update(name for name in single if row["runs"][name]["return"]==top)
        return not compatible
    paired_winners=sum(different_winners(g) for g in groups.values())
    deltas=[mean(r["runs"]["fixed_search"]["return"]-r["runs"][best_rate]["return"]
                 for r in g.values()) for g in groups.values()]
    diagnostics={"paired_tasks_better":sum(d>0 for d in deltas),
                 "paired_tasks_worse":sum(d<0 for d in deltas),
                 "paired_tasks_tied":sum(d==0 for d in deltas)}
    if "controller" in overall:
        pairs=[]
        for row in rows:
            a,b=(row["runs"][name] for name in ("controller","controller_no_probe"))
            if not (a["invalid"] or b["invalid"]) and a["candidates"][:2]==b["candidates"][:2]:
                pairs.append((a,b))
        diagnostics["controller_matched_first"]=len(pairs)
        diagnostics["controller_changed_followup"]=sum(a["candidates"][2]!=b["candidates"][2] for a,b in pairs)
        diagnostics["controller_minus_no_probe"]=overall["controller"]-overall["controller_no_probe"]
    return {**diagnostics,"best_constant":best_rate,"tasks_with_different_rate_winners":paired_winners,
            "feedback_selection_minus_constant":overall["fixed_search"]-overall[best_rate],
            "tasks":len(groups),"cases":len(rows),"mean_return":overall,
            "by_scale":{str(x):scores([g[x] for g in groups.values()]) for x in scales},
            "tasks_with_reversed_schedule_ranking":sum(switched(g) for g in groups.values()),
            "best_fixed_schedule":max(fixed,key=overall.get),"hindsight_schedule_ceiling":ceiling,
            "headroom_over_fixed":ceiling-best,"adaptive_minus_fixed":overall["adaptive_search"]-best,
            "invalid_actions":{n:sum(r["runs"][n]["invalid"] for r in rows) for n in overall}}


def evaluate(config,cases,split,seed_start,output,factory=None):
    cfg=replace(meta_config(config),split=split)
    options=trial_config(config)
    scales=cfg.backend_options["search_init_scales"]
    if cases<1 or len(scales)<2 or cfg.action_budget!=3 or options.episodes!=1:
        raise ValueError("Use positive cases, two or more scales and a single three-action episode")
    if options.search_mode!="live" or options.feedback_mode!="live" or len(set(scales))!=len(scales):
        raise ValueError("Expected live feedback and distinct scales")
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    with (output/"cases.jsonl").open("w") as stream:
        for i in range(cases):
            seed=seed_start+i
            family=cfg.families[i%len(cfg.families)]
            for scale in scales:
                local=replace(cfg,backend_options={**cfg.backend_options,"search_init_scales":[scale]})
                e=create_episode(local,seed,family)
                row={"seed":seed,"task":family,"split":split,"scale":scale,"scenario":e.fingerprint,
                     "task_digest":hashlib.sha256(json.dumps(vars(e.task),sort_keys=True).encode()).hexdigest(),"runs":{}}
                for name in [*BASELINES,*RATES,*(["controller","controller_no_probe"] if factory else [])]:
                    if name in RATES:
                        policy=fixed_commit(RATES[name])
                    else:
                        policy=factory() if name.startswith("controller") else llm_baseline(name)
                    opts=replace(options,search_mode="no_probe") if name=="controller_no_probe" else options
                    trial=run_trial(e,policy,opts)
                    row["runs"][name]={"return":trial["meta_return"],"invalid":trial["invalid_actions"],
                                       "steps":trial["gradient_steps"],**trial["episodes"][0]["search"]}
                rows.append(row)
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
    summary=summarize(rows,scales)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--cases",type=int,default=4)
    parser.add_argument("--split",choices=("validation","test_id","test_ood"),default="validation")
    parser.add_argument("--seed-start",type=int,default=1000000)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    root=json.loads(args.config.read_text())
    factory=None
    if args.adapter:
        from weight_space_env.grpo import load_model
        from weight_space_env.meta.interactive import LanguageSampler
        model,processor=load_model(root,args.adapter,trainable=False)
        model.eval()
        def factory():
            return LanguageSampler(model,processor,root,model.device,sample=False)
    print(json.dumps(evaluate(root,args.cases,args.split,args.seed_start,args.output_dir,factory),indent=2))
