"""Small two-GPU SFT/GRPO run and a matched archive intervention on validation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def summarize(path,training_path=None):
    report=json.loads((path/"validation/suite.json").read_text())
    if report["status"]!="complete":
        raise ValueError("Incomplete paired evaluation")
    runs={}
    controls={}
    for name in [*report["runs"],"adamw","sft"]:
        directory=path/"validation"/name if name in report["runs"] else path/("sft-eval" if name=="sft" else name)
        lines=(directory/"episodes.jsonl").read_text().splitlines()
        rows=[json.loads(line) for line in lines]
        if name=="reference":
            reference=rows
        if name in ("adamw","sft"):
            from weight_space_env.meta.scorecard import paired_scorecard
            controls[name]=paired_scorecard(rows,reference)["by_split"]["validation"]["metrics"]["meta_return"]
        runs[name]={"cases":len(rows),"actions":sum(r["actions_used"] for r in rows),
                    "exact_match":sum(r["last_query_exact_match"] for r in rows)/len(rows),
                    "mean_return":sum(r["meta_return"] for r in rows)/len(rows),
                    **{k:sum(r[k] for r in rows) for k in ("invalid_actions","gradient_steps",
                       "research_experiments","research_adoptions","archive_reads","archive_exposed")}}
    paired=report["comparisons"]["no_archive"]["balanced"]["by_split"]["validation"]
    effect=paired["metrics"]["meta_return"]
    ci=effect["uncertainty"]["ci95"]
    observed=runs["reference"]
    changed=report["comparisons"]["no_archive"]["action_effect"]["validation"]["changed_after_exposure"]
    if not observed["archive_exposed"]:
        status="no_archive_exposure"
    elif not observed["gradient_steps"]:
        status="no_student_updates"
    elif not changed:
        status="unchanged_actions"
    elif not paired["coverage_complete"] or ci is None:
        status="insufficient_coverage"
    else:
        status="positive" if ci[0]>0 else "negative" if ci[1]<0 else "inconclusive"
    log=((training_path or path)/"grpo/interactive_metrics.jsonl").read_text().splitlines()
    training=[json.loads(line) for line in log]
    rotated=report["comparisons"]["rotated_scores"]
    return {"archive_vs_empty_status":status,"changed_cases":changed,
            "return_delta_vs_adamw":controls["adamw"]["macro_mean"],
            "ci95_vs_adamw":controls["adamw"]["uncertainty"]["ci95"],
            "return_delta_vs_sft":controls["sft"]["macro_mean"],
            "changed_with_rotated_scores":rotated["action_effect"]["validation"]["changed_after_exposure"],
            "return_delta_vs_rotated":rotated["balanced"]["by_split"]["validation"]["metrics"]["meta_return"]["macro_mean"],
            "validation":runs,"paired_return_delta":effect["macro_mean"],
            "paired_ci95":ci,"optimizer_steps":training[-1]["optimizer_steps"],
            "sampled_actions":sum(row["model_calls"] for row in training),
            "invalid_sampled_actions":sum(row["invalid_actions"] for row in training),
            "learned_memory_size":training[-1]["research_memory_size"]}


def verify_history(path,families):
    memory=json.loads(path.read_text())["meta_env"]["backend_options"]["research_memory"]
    for family in families:
        rules={json.dumps(row["rule"],sort_keys=True) for row in memory if row["family"]==family}
        if len(rules)!=3:
            raise ValueError(f"Expected three distinct hypotheses for {family}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/qwen35_4b_research_agent_2x3090.json"))
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--sft-steps",type=int,default=64)
    parser.add_argument("--grpo-steps",type=int,default=2)
    parser.add_argument("--cases",type=int,default=4)
    args=parser.parse_args()
    if min(args.sft_steps,args.grpo_steps,args.cases)<1:
        parser.error("Use positive step and case counts")
    root=json.loads(args.config.read_text())
    env=root["meta_env"]
    if env.get("split","train")!="train" or env.get("backend")!="llm_student" or "experiment" not in env["allowed_ops"]:
        parser.error("Use a train-split research agent config")
    if not root.get("use_cpu"):
        import torch
        if torch.cuda.device_count()<2:
            parser.error("Expected two visible CUDA devices")
    # Keep prompts and generation costs bounded for a first hardware check.
    root.update(dataset_size=8,num_generations=2,gradient_accumulation_steps=1,
                max_completion_length=192,save_steps=args.sft_steps,sft_learning_rate=.0002)
    root["trial"]["episodes"]=1
    env.update(support_size=2,pool_size=2,feedback_size=2,query_size=4,gradient_budget=4,action_budget=4)
    env["backend_options"].update(retention_size=2,research_memory=[])
    folder=args.output_dir.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    root["sft_cache"]=str(folder/"demonstrations.json")
    config=folder/"pilot.json"
    config.write_text(json.dumps(root,indent=2)+"\n")
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")

    def launch(stage,module,*params):
        command=[sys.executable,"-m",module,*map(str,params),"--output-dir",str(folder/stage)]
        print("Starting",stage,flush=True)
        with (folder/(stage+".log")).open("w") as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)

    launch("sft","weight_space_env.grpo","--stage","sft","--config",config,"--max-steps",args.sft_steps)
    launch("grpo","weight_space_env.grpo","--stage","grpo","--config",config,
           "--adapter",folder/"sft","--max-steps",args.grpo_steps)
    # Use a fixed research baseline to supply three training comparisons per family.
    # This measures whether the controller can use evidence even if it saved none.
    history=config
    for i,stage in enumerate(("history-1","history-2","history")):
        launch(stage,"weight_space_env.meta.cli","trial","--config",history,"--baseline","explore_lora",
               "--splits","train","--cases",len(env["families"]),"--seed-start",3000000+i*len(env["families"]))
        history=folder/stage/"research_config.json"
    verify_history(history,env["families"])
    launch("validation","weight_space_env.meta.cli","trial","--config",folder/"history/research_config.json",
           "--adapter",folder/"grpo","--splits","validation","--cases",args.cases,"--exact-match",
           "--ablation-suite","--ablations","no_archive","rotated_scores")
    launch("adamw","weight_space_env.meta.cli","trial","--config",history,
           "--baseline","fixed_lora","--splits","validation","--cases",args.cases,"--exact-match")
    launch("sft-eval","weight_space_env.meta.cli","trial","--config",history,
           "--adapter",folder/"sft","--splits","validation","--cases",args.cases,"--exact-match")
    summary=summarize(folder)
    (folder/"pilot_results.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
