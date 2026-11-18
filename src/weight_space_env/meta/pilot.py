"""Bounded train-only calibration; recipes are selected using feedback, not query."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from .backends import create_episode
from .curriculum import TaskCurriculum
from .llm_tasks import public_augmentations
from .llm_baselines import llm_baseline
from .trials import quality_gain,retention_penalty,TrialConfig,trial_observation,episode_trial_config

PROTOCOL = "student-learnability-pilot-v1"


def run_pilot(config,options,cases=16,lrs=(1e-4,3e-4,1e-3),steps=None,seed_start=2000000,curriculum=None):
    if config.backend != "llm_student" or config.split != "train":
        raise ValueError("Pilot calibration requires llm_student and split=train; test scores cannot seed curriculum")
    options = episode_trial_config(options,config)
    if cases < 2 or not lrs or any(not math.isfinite(lr) or not 1e-6 <= lr <= .01 for lr in lrs):
        raise ValueError("Pilot needs >=2 cases and valid learning rates")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("Pilot steps must be positive")
    scheduler = TaskCurriculum(config,{**(curriculum or {}),"enabled":False},seed_start)
    if cases < 2*len(scheduler.cells):
        raise ValueError(f"Pilot requires at least {2*len(scheduler.cells)} cases for fit/holdout coverage of every cell")
    records,started = [],time.perf_counter()
    for index in range(cases):
        cell,family,cfg = scheduler.sample()
        prototype = create_episode(cfg,seed_start+index,family)
        branches = {"noop":prototype.clone()}
        branches["noop"].step({"op":"stop"})
        for data in ("support","source_synthesis","active_labels","source_filter"):
            if data == "source_synthesis" and "synthesize" not in cfg.allowed_ops:
                continue
            if data == "active_labels" and "label" not in cfg.allowed_ops:
                continue
            if data == "source_filter" and "select" not in cfg.allowed_ops:
                continue
            for lr in lrs:
                branch = prototype.clone()
                if data == "source_filter":
                    policy,memory = llm_baseline("curated_lora",lr=lr,steps=steps),""
                    while not branch.done:
                        reply = policy(trial_observation(branch,TrialConfig(episodes=1),0,memory))
                        action,memory = reply["action"],reply["memory"]
                        branch.step(action)
                        if action["op"] == "train":
                            if not branch.done:
                                branch.step({"op":"stop"})
                            break
                    branches[f"{data}/lr={lr:g}"] = branch
                    continue
                if data == "source_synthesis":
                    rows = public_augmentations(branch.snapshot())[:branch.synthetic_budget]
                    branch.step({"op":"synthesize","examples":rows})
                elif data == "active_labels":
                    ids = [row["id"] for row in branch.snapshot()["unlabeled_pool"][:min(4,cfg.label_budget)]]
                    if ids:
                        branch.step({"op":"label","ids":ids})
                if not branch.done:
                    n = len(branch.selected)
                    tokens = sum(len(branch.engine.encode(branch.dataset[i])[0]) for i in branch.selected)
                    count = min(steps or cfg.gradient_budget,cfg.gradient_budget,cfg.example_budget//n,branch.token_budget//tokens)
                    if count:
                        branch.step({"op":"train","steps":count,"lr":lr,"optimizer":"adamw"})
                    if not branch.done:
                        branch.step({"op":"stop"})
                branches[f"{data}/lr={lr:g}"] = branch
        # Freeze selection before the first query evaluation on this task.
        def feedback_value(branch):
            a,b = branch.initial_feedback,branch.feedback
            dense = (b["score"]-a["score"] if options.reward_mode == "score_gain"
                else max(-1.,min(1.,(a["content_loss"]-b["content_loss"])/max(a["content_loss"],options.loss_floor))))
            return dense-options.cost_weight*branch.total_cost
        selected = max(branches,key=lambda name:feedback_value(branches[name]))
        results = {name:branch.finish() for name,branch in branches.items()}
        qualities = {name:quality_gain(row["initial_query"],row["final_query"],options)-retention_penalty(row,options) for name,row in results.items()}
        records.append({"cell":cell,"family":family,"seed":seed_start+index,"split":"train",
            "scenario_digest":prototype.fingerprint,"feedback_selected":selected,"qualities":qualities,
            "feedback_selected_utility":qualities[selected]-options.cost_weight*results[selected]["cost"],
            "recipes":results})
    fit,holdout,visits = [],[],{}
    for record in records:
        seen = visits.get(record["cell"],0)
        record["pilot_partition"] = "fit" if seen%2 == 0 else "holdout"
        (fit if seen%2 == 0 else holdout).append(record)
        visits[record["cell"]] = seen+1
    names = list(records[0]["recipes"])
    fixed = max(names,key=lambda name:sum(r["qualities"][name]-options.cost_weight*r["recipes"][name]["cost"] for r in fit)/len(fit))
    by_family = {}
    for family in sorted({r["family"] for r in fit}):
        rows = [r for r in fit if r["family"] == family]
        by_family[family] = max(names,key=lambda name:sum(r["qualities"][name]-options.cost_weight*r["recipes"][name]["cost"] for r in rows)/len(rows))
    deltas = [r["feedback_selected_utility"]-(r["qualities"][fixed]-options.cost_weight*r["recipes"][fixed]["cost"]) for r in holdout]
    family_deltas = [r["feedback_selected_utility"]-(r["qualities"][by_family.get(r["family"],fixed)]
        -options.cost_weight*r["recipes"][by_family.get(r["family"],fixed)]["cost"]) for r in holdout]
    spreads = [max(r["qualities"].values())-min(r["qualities"].values()) for r in records]
    threshold = (curriculum or {}).get("quality_spread_floor",0.005)
    return {"protocol":PROTOCOL,"split":"train","student_fingerprint":prototype.engine.fingerprint,
        "cells":scheduler.cells,"reward_signature":reward_signature(options),
        "records":records,"cases":cases,"seconds":time.perf_counter()-started,
        "informative_fraction":sum(s>threshold for s in spreads)/len(spreads),
        "improvable_fraction":sum(max(r["qualities"].values())>threshold for r in records)/len(records),
        "mean_quality_spread":sum(spreads)/len(spreads),"best_fixed_recipe_on_fit":fixed,
        "fixed_recipes_by_family_on_fit":by_family,
        "fit_cases":len(fit),"holdout_cases":len(holdout),
        "feedback_selection_minus_fixed_on_holdout":sum(deltas)/len(deltas),
        "feedback_selection_minus_family_fixed_on_holdout":sum(family_deltas)/len(family_deltas),
        "note":"Train calibration only. Recipe selection uses feedback; query measures transfer. Not evidence of learned-controller efficacy."}


def reward_signature(options):
    return {k:asdict(options)[k] for k in ("reward_mode","accuracy_weight","loss_floor","cost_weight","retention_weight","retention_tolerance")}


def seed_curriculum(scheduler,path,student_fingerprint,options):
    options = episode_trial_config(options,scheduler.config)
    report = json.loads(Path(path).read_text())
    if report.get("protocol") != PROTOCOL or report.get("split") != "train" or report.get("student_fingerprint") != student_fingerprint:
        raise ValueError("Curriculum pilot must match the student and use train-only calibration")
    if report.get("cells") != scheduler.cells or report.get("reward_signature") != reward_signature(options):
        raise ValueError("Pilot task cells or reward settings changed")
    for record in report["records"]:
        if record.get("split") != "train" or record["cell"] not in scheduler.stats:
            raise ValueError("Invalid pilot curriculum cell/split")
        scheduler.observe(record["cell"],list(record["qualities"].values()))
