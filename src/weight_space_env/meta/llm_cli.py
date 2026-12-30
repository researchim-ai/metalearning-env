"""Adapt/export one student or evaluate matched LLM-student baselines."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from ..grpo import load_config,load_model
from .backends import create_episode
from .config import meta_config
from .llm_baselines import CHOICE_BASELINES,CURRICULUM_BASELINES,LLM_BASELINES,llm_baseline
from .session import execute_plan
from .trial_evaluation import compare,run,write_run
from .trials import TrialConfig,decode_reply,trial_observation,update_memory


def main():
    parser = argparse.ArgumentParser(description="LLM student: adapt/export and matched baselines")
    sub = parser.add_subparsers(dest="command",required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--student-adapter",required=True)
    predict.add_argument("--question",required=True)
    predict.add_argument("--device",help="Override exported student device, e.g. cpu or cuda:1")
    search = sub.add_parser("discover")
    search.add_argument("--config",required=True)
    search.add_argument("--cases",type=int,default=8)
    search.add_argument("--generations",type=int,default=1)
    search.add_argument("--seed-rule",action="append",default=[],help="Include a rule.json at the search LR")
    search.add_argument("--archive",help="SQLite archive of past rules and used training tasks")
    search.add_argument("--ranks",nargs="+",type=int,help="Compare LoRA ranks at fixed alpha/rank")
    search.add_argument("--lr",type=float,default=2e-4)
    search.add_argument("--seed-start",type=int,default=2000000)
    search.add_argument("--output-dir",default="runs/rule-search")
    pilot = sub.add_parser("pilot")
    pilot.add_argument("--config",required=True)
    pilot.add_argument("--cases",type=int,default=16)
    pilot.add_argument("--lrs",type=float,nargs="+",default=[1e-4,3e-4,1e-3])
    pilot.add_argument("--steps",type=int)
    pilot.add_argument("--seed-start",type=int,default=2000000)
    pilot.add_argument("--output-dir",default="runs/student-pilot")
    for command in ("adapt","benchmark"):
        p = sub.add_parser(command)
        p.add_argument("--config",required=True)
        p.add_argument("--split",choices=("train","validation","test_id","test_ood"),default="test_id")
        p.add_argument("--seed-start",type=int,default=1000000)
        p.add_argument("--output-dir",default="runs/student-"+command)
        p.add_argument("--exact-match",action="store_true")
        if command == "adapt":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--baseline",choices=LLM_BASELINES)
            group.add_argument("--plan",help="JSON file {'plan':[...]} to execute")
            group.add_argument("--adapter",help="Trained controller adapter; feedback-conditioned generation")
            p.add_argument("--family")
        else:
            p.add_argument("--baselines",nargs="+",choices=LLM_BASELINES)
            p.add_argument("--cases",type=int,default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "predict":
        from peft import load_peft_weights
        from .student import student_engine
        path = Path(args.student_adapter)
        saved = json.loads((path/"adaptation.json").read_text())
        options = dict(saved["student"])
        if args.device:
            options["device"] = args.device
        engine = student_engine(options)
        if engine.fingerprint != saved["student_fingerprint"]:
            raise ValueError("Exported student base/config changed; refusing to apply adapter to a different model")
        state = {"adapter":load_peft_weights(path,device="cpu"),"optimizer":None,"optimizer_kind":None}
        print(json.dumps(engine.generate(state,args.question,saved["context"])))
        return
    root = load_config(args.config)
    if args.command == "discover":
        from .rule_search import discover
        report=discover(meta_config(root),args.cases,args.seed_start,args.lr,
                        generations=args.generations,archive_path=args.archive,ranks=args.ranks,
                        seed_rules=[load_config(path) for path in args.seed_rule])
        output=Path(args.output_dir)
        output.mkdir(parents=True,exist_ok=True)
        root["meta_env"]["backend_options"]["student"]=report["student"]
        root["meta_env"]["backend_options"]["teacher_recipe"]=report["recipe"]
        for name,data in (("search",report),("rule",report["recipe"]),("warmstart",root)):
            (output/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        print(json.dumps({"rank":report["student"].get("rank",8),"recipe":report["recipe"],
                          "steps":report["total_gradient_steps"],"recalled":len(report["recalled"]),
                          "audit_delta_vs_adamw":report["audit_delta_vs_adamw"]}))
        return
    if args.command == "pilot":
        from .pilot import run_pilot
        from .trials import trial_config
        report = run_pilot(meta_config(root),trial_config(root),args.cases,args.lrs,args.steps,args.seed_start,root.get("curriculum"))
        output = Path(args.output_dir)
        output.mkdir(parents=True,exist_ok=True)
        (output/"pilot.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k != "records"}))
        return
    cfg = replace(meta_config(root),split=args.split)
    if cfg.backend != "llm_student":
        parser.error("Requires meta_env.backend=llm_student")
    if args.exact_match:
        cfg = replace(cfg,backend_options={**cfg.backend_options,"query_exact_match":True})
    if args.command == "benchmark":
        from .trials import trial_config
        reference,comparisons = None,{}
        from .adaptive_search import BASELINES as search_baselines
        defaults=CHOICE_BASELINES if "choose" in cfg.allowed_ops else [n for n in LLM_BASELINES if n not in (*CHOICE_BASELINES,*search_baselines)]
        if "propose" in cfg.allowed_ops:
            defaults=search_baselines
        names = args.baselines or [name for name in defaults if (name != "fewshot" or "context" in cfg.allowed_ops)
                                   and (name not in ("research_lora","explore_lora") or "experiment" in cfg.allowed_ops)
                                   and (name != "rule_lora" or cfg.backend_options.get("optimizer_rules"))
                                   and (name not in CURRICULUM_BASELINES or cfg.backend_options.get("curriculum"))
                                   and (name != "active_lora" or "label" in cfg.allowed_ops)
                                   and (name != "distill_lora" or "distill" in cfg.allowed_ops)
                                   and (name != "curated_lora" or "select" in cfg.allowed_ops)]
        for name in names:
            report = run(cfg,trial_config(root),lambda n=name:llm_baseline(n),args.cases,(args.split,),args.seed_start)
            write_run(report,Path(args.output_dir)/name)
            if reference is None:
                reference = report["records"]
                reference_name = name
            else:
                comparisons[name] = compare(reference,report["records"])
            print(json.dumps({"baseline":name,"cases":len(report["records"])}),flush=True)
        Path(args.output_dir,"comparison.json").write_text(json.dumps({"reference":reference_name,"comparisons":comparisons},indent=2)+"\n")
        return
    episode = create_episode(cfg,args.seed_start,args.family)
    if args.plan:
        execute_plan(episode,json.loads(Path(args.plan).read_text()),finalize=False)
    else:
        if args.baseline:
            policy = llm_baseline(args.baseline)
        else:
            from .interactive import LanguageSampler
            model,processor = load_model(root,args.adapter,trainable=False)
            if not root.get("qlora",False):
                model.to("cpu" if root.get("use_cpu") or not torch.cuda.is_available() else "cuda:0")
            model.eval()
            policy = LanguageSampler(model,processor,root,model.device,sample=False)
        from .trials import trial_config
        options,memory = replace(trial_config(root),episodes=1),""
        while not episode.done:
            obs = trial_observation(episode,options,0,memory)
            reply = policy(obs)
            try:
                action,proposed = decode_reply(reply,options.memory_chars)
            except (ValueError,TypeError,KeyError):
                action,proposed = {"op":"invalid_reply"},memory
            event = episode.step(action)
            public_event = event if options.feedback_mode == "live" else {**event,"feedback":episode.initial_feedback}
            memory = update_memory(options,proposed,action,public_event,obs,0)
    result = episode.finish()
    output = Path(args.output_dir)
    episode.export(output/"student-adapter")
    (output/"result.json").write_text(json.dumps({"scenario_digest":episode.fingerprint,"result":result,
        "events":episode.events,"outer_usage":dict(getattr(locals().get("policy"),"usage",{}))},indent=2)+"\n")
    print(json.dumps({"output_dir":str(output),"query_gain":result["query_gain"],"invalid_actions":result["invalid_actions"]}))


if __name__ == "__main__":
    main()
