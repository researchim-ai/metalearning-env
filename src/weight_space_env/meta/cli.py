import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from ..grpo import load_config, load_model
from .backends import create_episode
from .config import MetaConfig, meta_config
from .evaluation import BASELINES, baseline_policy, compare, llm_policy, run, write_run


def main():
    p = argparse.ArgumentParser(description="General episodic meta-learning: inspect, benchmark, evaluate, compare")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("catalog",help="List implemented task families and adaptation mechanisms")
    transfer = sub.add_parser("transfer",help="Generate disjoint family-held-out post-training configs")
    transfer.add_argument("--config",required=True)
    transfer.add_argument("--holdout",nargs="+",required=True)
    transfer.add_argument("--output-dir",required=True)
    deploy = sub.add_parser("deploy",help="Run an exported harness without an environment")
    deploy.add_argument("--artifact",required=True)
    deploy.add_argument("--question",required=True)
    deploy.add_argument("--device")
    adapt = sub.add_parser("adapt",help="One public-only harness adaptation and artifact export")
    adapt.add_argument("--config",required=True)
    adapt.add_argument("--adapter")
    adapt.add_argument("--baseline",choices=("harness_joint","harness_source"))
    adapt.add_argument("--family")
    adapt.add_argument("--seed",type=int,default=1000000)
    adapt.add_argument("--output-dir",required=True)
    for name in ("inspect", "benchmark", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--config")
        s.add_argument("--seed-start", type=int, default=1000000)
        s.add_argument("--splits", nargs="+", choices=("train", "validation", "test_id", "test_ood"), default=["test_id"])
        s.add_argument("--episodes", type=int, default=32)
        s.add_argument("--families", nargs="+")
        s.add_argument("--hidden", type=int)
        s.add_argument("--support-size", type=int)
        s.add_argument("--gradient-budget", type=int)
        s.add_argument("--output-dir", default=f"runs/meta-{name}")
        if name == "benchmark":
            s.add_argument("--baselines", nargs="+", choices=BASELINES, default=list(BASELINES))
        if name == "evaluate":
            s.add_argument("--adapter")
            s.add_argument("--interaction", choices=("plan", "interactive"), default="plan")
    s = sub.add_parser("compare")
    s.add_argument("runs", nargs="+", help="label=episodes.jsonl; first run is the reference")
    s.add_argument("--output", default="runs/meta-comparison.json")
    s = sub.add_parser("trial")
    s.add_argument("--config",required=True)
    s.add_argument("--adapter")
    s.add_argument("--optimizer-rule",help="Replay a discovered rule JSON on LoRA students")
    from .llm_baselines import LLM_BASELINES
    from .agent_baselines import BASELINES as AGENT_BASELINES
    s.add_argument("--baseline",choices=tuple(dict.fromkeys(("noop","adam","feedback_adam","sgd","rms_momentum","multitask_baseline","harness_source","harness_joint",*LLM_BASELINES,*AGENT_BASELINES))))
    s.add_argument("--cases",type=int,default=32)
    s.add_argument("--splits",nargs="+",choices=("train","validation","test_id","test_ood"),default=["test_id"])
    s.add_argument("--seed-start",type=int,default=1000000)
    s.add_argument("--memory-mode",choices=("learned","none","summary","within_attempt"))
    s.add_argument("--replay-mode",choices=("enabled","disabled"))
    s.add_argument("--train-selection-mode",choices=("selected","all_support"))
    s.add_argument("--checkpoint-mode",choices=("enabled","disabled"))
    s.add_argument("--adaptation-mode",choices=("both","harness_only","weights_only","neither"))
    s.add_argument("--storage-mode",choices=("enabled","disabled"),help="Ablate stream or research memory; preserves task identity")
    s.add_argument("--feedback-mode",choices=("live","frozen"))
    s.add_argument("--ablation-suite",action="store_true",help="Run matched reference and applicable ablations; loads controller once")
    s.add_argument("--student-suite",help="JSON mapping of target names to student model overrides")
    s.add_argument("--references",nargs="+",help="Fixed baselines for the cross-student suite")
    s.add_argument("--ablations",nargs="+",help="Restrict suite to named ablations")
    s.add_argument("--cells",action="store_true",help="Uniformly evaluate each curriculum cell; cases is per cell")
    s.add_argument("--exact-match",action="store_true",help="Additionally generate student query answers (llm_student only)")
    s.add_argument("--output-dir",default="runs/cross-episode-eval")
    s = sub.add_parser("select")
    s.add_argument("--expert",required=True,help="Validation episodes.jsonl")
    s.add_argument("--candidate",required=True,help="Matched validation episodes.jsonl")
    s.add_argument("--history",default="runs/validation-history.json")
    s.add_argument("--output",default="runs/validation-selection.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "transfer":
        from .transfer import write_protocol
        print(json.dumps(write_protocol(load_config(args.config),args.holdout,args.output_dir)))
        return
    if args.command == "deploy":
        from .deployment import HarnessRunner
        print(json.dumps(HarnessRunner(args.artifact,args.device).answer(args.question)))
        return
    if args.command == "adapt":
        from .deployment import adapt_and_export
        from .trials import trial_config
        from .trial_evaluation import baseline
        from .interactive import LanguageSampler
        root=load_config(args.config)
        from .transfer import validate_transfer
        validate_transfer(root,adapter=args.adapter)
        cfg=meta_config(root)
        if cfg.backend != "harness":
            p.error("adapt requires a dedicated harness config")
        if Path(args.output_dir).exists():
            p.error("Artifact destination already exists; choose a new directory")
        if args.baseline:
            policy=baseline(args.baseline)
        else:
            model,processor=load_model(root,args.adapter,trainable=False)
            if not root.get("qlora",False):
                model.to("cuda" if torch.cuda.is_available() and not root.get("use_cpu") else "cpu")
            model.eval()
            policy=LanguageSampler(model,processor,root,model.device,sample=False)
        episode=create_episode(cfg,args.seed,args.family)
        print(json.dumps(adapt_and_export(episode,policy,trial_config(root),args.output_dir)))
        return
    if args.command == "catalog":
        from .catalog import task_catalog
        print(json.dumps(task_catalog(),indent=2))
        return
    if args.command=="select":
        from .selection import BalancedSelector
        path=Path(args.history)
        selector=BalancedSelector(json.loads(path.read_text()) if path.exists() else {})
        read=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]
        decision=selector.compare(read(args.expert),read(args.candidate))
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(selector.history,indent=2)+"\n")
        output=Path(args.output)
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps({**decision,"expert":args.expert,"candidate":args.candidate},indent=2)+"\n")
        print(json.dumps(decision))
        return
    if args.command=="trial":
        from .interactive import LanguageSampler
        from .trials import trial_config
        from .trial_evaluation import baseline, run as run_trials, write_run as write_trials
        if args.ablations and not args.ablation_suite:
            p.error("--ablations requires --ablation-suite")
        if args.references and not args.student_suite:
            p.error("--references requires --student-suite")
        if args.student_suite and (args.ablation_suite or "train" in args.splits):
            p.error("Student suite requires evaluation splits and a separate run from ablations")
        root=load_config(args.config)
        from .transfer import validate_transfer
        validate_transfer(root,adapter=args.adapter)
        if root.get("transfer_protocol",{}).get("role") in ("validation_seen","test_unseen") and "train" in args.splits:
            p.error("Transfer evaluation cannot use train split")
        role=root.get("transfer_protocol",{}).get("role")
        if role=="test_unseen" and set(args.splits)-{"test_id","test_ood"}:
            p.error("Held-out transfer evaluation requires test_id/test_ood")
        if role=="validation_seen" and args.splits != ["validation"]:
            p.error("Seen validation config requires --splits validation")
        cfg = meta_config(root)
        if args.exact_match:
            if cfg.backend not in ("llm_student", "harness", "continual_harness"):
                p.error("--exact-match requires llm_student or harness")
            cfg = replace(cfg,backend_options={**cfg.backend_options,"query_exact_match":True})
        options=trial_config(root)
        if args.memory_mode:
            options=replace(options,memory_mode=args.memory_mode)
        if args.replay_mode:
            options=replace(options,replay_mode=args.replay_mode)
        if args.train_selection_mode:
            options=replace(options,train_selection_mode=args.train_selection_mode)
        if args.checkpoint_mode:
            options=replace(options,checkpoint_mode=args.checkpoint_mode)
        if args.adaptation_mode:
            options=replace(options,adaptation_mode=args.adaptation_mode)
        if args.storage_mode:
            options=replace(options,storage_mode=args.storage_mode)
        if args.feedback_mode:
            options=replace(options,feedback_mode=args.feedback_mode)
        if args.ablation_suite and args.ablations:
            from .ablations import variants
            available=variants(cfg,options)
            if len(set(args.ablations))!=len(args.ablations) or set(args.ablations)-available.keys():
                p.error("Applicable ablations: "+", ".join(available))
        recipe=None
        if args.optimizer_rule:
            from .rule_search import rule_policy
            if args.baseline or args.adapter or cfg.backend!="llm_student" or not cfg.backend_options.get("optimizer_rules"):
                p.error("--optimizer-rule requires a rule-enabled llm_student without --baseline or --adapter")
            recipe=load_config(args.optimizer_rule)
            policy=rule_policy(recipe)
            factory=lambda:policy
        elif args.baseline:
            if cfg.backend == "llm_student" and args.baseline not in (*LLM_BASELINES,"multitask_baseline"):
                p.error("LLM student requires a student baseline, e.g. fixed_lora or source_synthesis")
            factory=lambda:baseline(args.baseline)
        else:
            model,processor=load_model(root,args.adapter,trainable=False)
            if not root.get("qlora",False):
                model.to("cuda" if torch.cuda.is_available() and not root.get("use_cpu") else "cpu")
            model.eval()
            factory=lambda:LanguageSampler(model,processor,root,model.device,sample=False)
        evaluation_cells = root.get("curriculum",{}).get("cells")
        if args.cells:
            from .curriculum import TaskCurriculum
            from .backends import episode_families
            evaluation_cells = TaskCurriculum(cfg, {**root.get("curriculum",{}), "enabled": False},
                                             families=episode_families(cfg)).cells
        if args.student_suite:
            from .student_suite import run_student_suite
            report=run_student_suite(cfg,options,factory,load_config(args.student_suite),args.output_dir,
                cases=args.cases,splits=args.splits,seed_start=args.seed_start,
                cells=evaluation_cells if args.cells else None,visual=root.get("visual_observations",False),
                references=args.references,policy={"model":root.get("model"),"adapter":args.adapter,
                    "baseline":args.baseline,"optimizer_rule":recipe,"transfer_protocol":root.get("transfer_protocol")})
            print(json.dumps({"status":report["status"],"students":list(report["students"]),"output_dir":args.output_dir}))
            return
        if args.ablation_suite:
            from .ablations import run_suite
            report=run_suite(cfg,options,factory,args.output_dir,args.cases,tuple(args.splits),args.seed_start,
                root.get("visual_observations",False),evaluation_cells,args.cells,args.ablations,
                policy_identity={"model":root.get("model"),"adapter":args.adapter,"baseline":args.baseline,"optimizer_rule":recipe,"transfer_protocol":root.get("transfer_protocol")},
                progress=lambda name,status:print(json.dumps({"variant":name,"status":status}),flush=True))
            print(json.dumps({"status":report["status"],"variants":len(report["runs"]),"output_dir":args.output_dir}))
            return
        if args.cells:
            from .trial_evaluation import run_cells
            report=run_cells(cfg,options,factory,evaluation_cells,args.cases,tuple(args.splits),args.seed_start,root.get("visual_observations",False))
        else:
            report=run_trials(cfg,options,factory,args.cases,tuple(args.splits),args.seed_start,root.get("visual_observations",False))
        if root.get("transfer_protocol"):
            report["transfer_protocol"]=root["transfer_protocol"]
        if recipe:
            report["optimizer_rule"]=recipe
        write_trials(report,args.output_dir)
        if args.splits==["train"]:
            from .research import initial_memory,merge_findings,save_memory
            notebook=initial_memory(cfg)
            if notebook is not None:
                save_memory(args.output_dir,root,merge_findings(notebook,report["records"]))
        print(json.dumps({"cases":len(report["records"]),"output_dir":args.output_dir}))
        return
    if args.command == "compare":
        if len(args.runs)<2:
            p.error("Require at least two labeled runs")
        runs = {}
        for item in args.runs:
            label, path = item.split("=", 1)
            if label in runs:
                p.error("Duplicate run label")
            runs[label] = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        reference, *others = runs
        if runs[reference] and runs[reference][0]["protocol"]=="cross-episode-meta-eval-v1":
            from .trial_evaluation import compare as compare_trials
            compare_fn=compare_trials
        else:
            compare_fn=compare
        result = {}
        for name in others:
            result[name] = {"all": compare_fn(runs[reference], runs[name])}
            if compare_fn is not compare:
                from .scorecard import paired_scorecard
                result[name]["balanced"] = paired_scorecard(runs[reference], runs[name])
            cells = sorted({(r["split"], r["task"]) for r in runs[reference]})
            for split, family in cells:
                result[name][split+"/"+family] = compare_fn(
                    [r for r in runs[reference] if (r["split"],r["task"]) == (split,family)],
                    [r for r in runs[name] if (r["split"],r["task"]) == (split,family)])
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"reference": reference, "comparisons": result}, indent=2)+"\n")
        print(json.dumps({"output": str(output)}))
        return
    root = load_config(args.config) if args.config else {}
    cfg = meta_config(root)
    overrides = {k: getattr(args, k) for k in ("hidden", "support_size", "gradient_budget") if getattr(args, k) is not None}
    if args.families:
        if cfg.backend == "policy_repair":
            overrides["policy_env"] = {**cfg.policy_env, "tasks": args.families}
        else:
            overrides["families"] = tuple(args.families)
    cfg = replace(cfg, **overrides)
    if args.command == "inspect":
        print(json.dumps(create_episode(replace(cfg, split=args.splits[0]), args.seed_start).snapshot(), indent=2))
    elif args.command == "benchmark":
        for name in args.baselines:
            report = run(cfg, lambda c: baseline_policy(name, c), args.episodes, tuple(args.splits), args.seed_start,
                         "interactive" if name == "feedback_adam" else "plan")
            write_run(report, Path(args.output_dir)/name)
            print(json.dumps({"baseline": name, "episodes": len(report["records"]), "output_dir": args.output_dir}), flush=True)
    else:
        if not args.config:
            p.error("LLM evaluation requires --config")
        model, processor = load_model(root, args.adapter, trainable=False)
        if not root.get("qlora", False):
            model.to("cuda" if torch.cuda.is_available() and not root.get("use_cpu") else "cpu")
        model.eval()
        report = run(cfg, lambda c: llm_policy(model, processor, root, args.interaction == "plan"),
            args.episodes, tuple(args.splits), args.seed_start, args.interaction, root.get("visual_observations", False))
        write_run(report, args.output_dir)
        print(json.dumps({"episodes": len(report["records"]), "output_dir": args.output_dir}))


if __name__ == "__main__":
    main()
