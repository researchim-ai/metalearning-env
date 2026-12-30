"""Reproduce the two-GPU optimizer search pilot and matched validation controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def summarize(path):
    from weight_space_env.meta.adaptive_search import BASELINES
    from weight_space_env.meta.scorecard import paired_scorecard

    report=json.loads((path/"eval/suite.json").read_text())
    if report["status"]!="complete":
        raise ValueError("Incomplete evaluation")
    folders={name:path/"eval"/name for name in report["runs"]}
    folders["sft"]=path/"sft-eval"
    folders.update({name:path/"baselines"/name for name in BASELINES})
    records={name:list(map(json.loads,(folder/"episodes.jsonl").read_text().splitlines()))
             for name,folder in folders.items()}
    stats={}
    for name,rows in records.items():
        stats[name]={"cases":len(rows),"mean_return":sum(r["meta_return"] for r in rows)/len(rows),
                     "complete_valid":sum(int(not r["invalid_actions"] and r["search_committed"]) for r in rows),
                     "valid_best":sum(int(not r["invalid_actions"] and r["search_best_selected"]) for r in rows),
                     "invalid_actions":sum(r["invalid_actions"] for r in rows)}
        if name!="reference":
            paired=paired_scorecard(rows,records["reference"])["by_split"]["validation"]
            delta=paired["metrics"]["meta_return"]
            stats[name].update(reference_minus_control=delta["macro_mean"],ci95=delta["uncertainty"]["ci95"])
    log=list(map(json.loads,(path/"grpo/interactive_metrics.jsonl").read_text().splitlines()))
    return {"runs":stats,"optimizer_steps":log[-1]["optimizer_steps"],
            "invalid_sampled_actions":sum(r["invalid_actions"] for r in log),
            "sampled_actions":sum(r["model_calls"] for r in log),
            "interventions":{name:report["comparisons"][name]["search_effect"]["validation"]
                             for name in ("no_probe","flip_probe")}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/qwen25_1b5_adaptive_search_2x3090.json"))
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--sft-steps",type=int,default=128)
    parser.add_argument("--grpo-steps",type=int,default=2)
    parser.add_argument("--cases",type=int,default=4)
    args=parser.parse_args()
    if min(args.cases,args.sft_steps,args.grpo_steps)<1:
        parser.error("Use positive step and case counts")
    config=json.loads(args.config.read_text())
    env=config["meta_env"]
    if env.get("split","train")!="train" or set(env["allowed_ops"])!={"propose","commit"}:
        parser.error("Expected a training config for adaptive optimizer search")
    folder=args.output_dir.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    config_path=folder/"pilot.json"
    config_path.write_text(json.dumps(config,indent=2)+"\n")

    def launch(stage,module,*params):
        command=[sys.executable,"-m","weight_space_env."+module,*map(str,params),
                 "--config",str(config_path),"--output-dir",str(folder/stage)]
        print("Starting",stage,flush=True)
        with (folder/(stage+".log")).open("w") as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)

    launch("sft","grpo","--stage","sft","--max-steps",args.sft_steps)
    launch("grpo","grpo","--adapter",folder/"sft","--max-steps",args.grpo_steps)
    trial=["trial","--splits","validation","--cases",args.cases]
    launch("eval","meta.cli",*trial,"--adapter",folder/"grpo","--ablation-suite","--ablations","no_probe","flip_probe")
    launch("sft-eval","meta.cli",*trial,"--adapter",folder/"sft")
    launch("baselines","meta.llm_cli","benchmark","--split","validation","--cases",args.cases)
    summary=summarize(folder)
    (folder/"pilot_results.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
