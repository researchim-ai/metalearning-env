"""Reproducible pilot -> recovery SFT -> multi-task RL -> validation ablations.

This command runs expensive work only on the configured devices. A pilot with
no measurable task signal stops before controller training unless --force is set.
All automatic comparisons use validation; final tests remain a separate command.
"""
import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path

import torch

from ..grpo import load_config,load_model,train
from .config import meta_config
from .interactive import LanguageSampler
from .llm_baselines import llm_baseline
from .llm_tasks import TEXT_TASK_REVISION
from .pilot import run_pilot
from .trial_evaluation import compare,run_cells,write_run
from .trials import trial_config


def evaluate_controller(root,adapter,output,cases,ablations=False):
    cfg = meta_config(root)
    cfg = replace(cfg,backend_options={**cfg.backend_options,"query_exact_match":True})
    options = trial_config(root)
    cells = root.get("curriculum",{}).get("cells")
    model,processor = load_model(root,str(adapter),trainable=False)
    if not root.get("qlora",False):
        model.to("cpu" if root.get("use_cpu") or not torch.cuda.is_available() else "cuda:0")
    model.eval()
    reports = {}
    variants = {"live":options}
    if ablations:
        variants.update(no_memory=replace(options,memory_mode="none"),frozen_feedback=replace(options,feedback_mode="frozen"))
    for name,settings in variants.items():
        factory = lambda:LanguageSampler(model,processor,root,model.device,sample=False)
        report = run_cells(cfg,settings,factory,cells,cases,("validation",))
        write_run(report,Path(output)/name)
        reports[name] = report["records"]
    del model,processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reports


def run_recipe(root,output,pilot_cases=16,sft_steps=100,rl_steps=200,validation_cases=4,force=False):
    from .interactive_training import validate_student_layout
    validate_student_layout(root)
    cfg,options = meta_config(root),trial_config(root)
    if cfg.backend != "llm_student" or cfg.split != "train":
        raise ValueError("Recipe requires llm_student with train split")
    for count in (sft_steps,rl_steps,validation_cases):
        if type(count) is not int or count < 1:
            raise ValueError("Recipe steps and validation cases must be positive")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    signature = hashlib.sha256(json.dumps({"config":root,"pilot_cases":pilot_cases,"sft_steps":sft_steps,
        "rl_steps":rl_steps,"validation_cases":validation_cases,"version":2,"task_revision":TEXT_TASK_REVISION},sort_keys=True).encode()).hexdigest()
    manifest = output/"recipe_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"] != signature:
        raise ValueError("Recipe output belongs to another configuration; use a new output directory")
    manifest.write_text(json.dumps({"signature":signature},indent=2)+"\n")
    torch.set_num_threads(root.get("cpu_threads",1))
    pilot_path = output/"pilot.json"
    if pilot_path.exists():
        pilot = json.loads(pilot_path.read_text())
    else:
        pilot = run_pilot(cfg,options,pilot_cases,curriculum=root.get("curriculum"))
        pilot_path.write_text(json.dumps(pilot,indent=2)+"\n")
    informative_floor = root.get("pilot_min_informative_fraction",.25)
    improvable_floor = root.get("pilot_min_improvable_fraction",.25)
    if not 0 <= informative_floor <= 1 or not 0 <= improvable_floor <= 1:
        raise ValueError("Invalid pilot readiness fractions")
    if (pilot["informative_fraction"] < informative_floor or pilot["improvable_fraction"] < improvable_floor) and not force:
        status = {"status":"insufficient_pilot_signal","informative_fraction":pilot["informative_fraction"],
            "improvable_fraction":pilot["improvable_fraction"],
            "next":"Adjust tasks/student/inner budget after inspecting pilot.json, then use a new run directory. --force bypasses this diagnostic gate."}
        (output/"status.json").write_text(json.dumps(status,indent=2)+"\n")
        return status
    root = {**root,"curriculum":{**root.get("curriculum",{}),"pilot_path":str(pilot_path)},
            "sft_cache":str(output/"sft_examples.json")}
    (output/"config.json").write_text(json.dumps(root,indent=2)+"\n")
    sft_dir,grpo_dir = output/"sft",output/"grpo"
    if not (sft_dir/"adapter_config.json").exists():
        trainer = train({**root,"output_dir":str(sft_dir),"max_steps":sft_steps},stage="sft")
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not (grpo_dir/"interactive_state.pt").exists():
        checkpoints = list(grpo_dir.glob("checkpoint-*/interactive_state.pt"))
        latest = max(checkpoints,key=lambda p:int(p.parent.name.split("-")[-1])).parent if checkpoints else None
        result = train({**root,"output_dir":str(grpo_dir),"max_steps":rl_steps},
                       adapter=None if latest else str(sft_dir),resume=str(latest) if latest else None)
        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        state = torch.load(grpo_dir/"interactive_state.pt",map_location="cpu",weights_only=True)
        if state["iteration"] < rl_steps:
            raise ValueError("Partial GRPO run found; resume it with wse-grpo --resume before rerunning the recipe")
    eval_cfg = replace(cfg,backend_options={**cfg.backend_options,"query_exact_match":True})
    fixed = pilot["best_fixed_recipe_on_fit"]
    def recipe_policy(name):
        if name == "noop":
            return llm_baseline("noop")
        data,rate = name.split("/lr=")
        mode = {"support":"fixed_lora","source_synthesis":"source_synthesis","active_labels":"active_lora","source_filter":"curated_lora"}[data]
        return llm_baseline(mode,lr=float(rate),steps=None)
    def fixed_factory():
        fallback = recipe_policy(fixed)
        policies = {family:recipe_policy(name) for family,name in pilot["fixed_recipes_by_family_on_fit"].items()}
        return lambda obs:policies.get(obs["task"],fallback)(obs)
    baseline = run_cells(eval_cfg,options,fixed_factory,root.get("curriculum",{}).get("cells"),validation_cases,("validation",))
    write_run(baseline,output/"validation"/"fixed")
    sft = evaluate_controller(root,sft_dir,output/"validation"/"sft",validation_cases)["live"]
    grpo = evaluate_controller(root,grpo_dir,output/"validation"/"grpo",validation_cases,ablations=True)
    comparisons = {"grpo_minus_sft":compare(sft,grpo["live"]),
        "grpo_minus_fixed":compare(baseline["records"],grpo["live"]),
        "memory_gain":compare(grpo["no_memory"],grpo["live"]),
        "live_feedback_gain":compare(grpo["frozen_feedback"],grpo["live"])}
    status = {"status":"complete","pilot_informative_fraction":pilot["informative_fraction"],
        "fixed_recipe_chosen_on_pilot_fit":fixed,"comparisons":comparisons,
        "fixed_recipes_by_family_on_fit":pilot["fixed_recipes_by_family_on_fit"],
        "note":"Validation diagnostics only. Inspect task-level results and CIs; final ID/OOD tests and multiple training seeds are still required."}
    (output/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/qwen35_4b_meta_curriculum_2x3090.json")
    parser.add_argument("--output-dir",default="runs/meta-recipe")
    parser.add_argument("--pilot-cases",type=int,default=16)
    parser.add_argument("--sft-steps",type=int,default=100)
    parser.add_argument("--rl-steps",type=int,default=200)
    parser.add_argument("--validation-cases",type=int,default=4,help="Cases per curriculum cell")
    parser.add_argument("--force",action="store_true",help="Run controller training even when pilot finds zero informative tasks")
    args = parser.parse_args()
    result = run_recipe(load_config(args.config),args.output_dir,args.pilot_cases,args.sft_steps,args.rl_steps,args.validation_cases,args.force)
    print(json.dumps(result))
    if result["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
