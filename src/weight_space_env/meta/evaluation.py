"""Matched episodes for baselines and language meta-learners."""
from dataclasses import asdict, replace
import json
import math
import time
from pathlib import Path

import torch

from ..language import parse_completion
from .backends import create_episode, episode_families
from .reward import episode_images
from .session import execute_plan, observation_messages
from .teachers import optimizer_plan

PROTOCOL = "meta-learning-eval-v1"
BASELINES = ("noop", "sgd", "adam", "active_adam", "feedback_adam")


def active_ids(observation, count=4):
    pool = observation.get("unlabeled_pool", {})
    if not pool.get("ids"):
        return []
    distance = torch.cdist(torch.tensor(pool["inputs"]), torch.tensor(observation["support"]["inputs"])).amin(1)
    positions = distance.argsort(descending=True)[:min(count, observation["budgets"]["labels_remaining"])].tolist()
    return [pool["ids"][i] for i in positions]


def baseline_policy(name, config):
    if name not in BASELINES:
        raise ValueError("Unknown meta baseline")
    if config.backend != "supervised" and name != "noop":
        raise ValueError("Optimizer baselines require the supervised backend")
    previous, lr = None, 0.03

    def policy(observation):
        nonlocal previous, lr
        if name == "feedback_adam":
            score = observation["feedback"]["score"]
            if previous is not None and score < previous:
                lr = max(1e-4, lr/2)
            previous = score
            remaining = min(observation["budgets"]["gradient_steps_remaining"],
                observation["budgets"]["training_examples_remaining"]//len(observation["support"]["inputs"]))
            return ({"op": "train", "steps": min(4, remaining), "lr": lr, "optimizer": "adam"}
                    if remaining else {"op": "stop"})
        if name == "noop":
            return {"plan": []}
        return optimizer_plan(config, optimizer="sgd" if name == "sgd" else "adam",
                              active_ids=active_ids(observation) if name == "active_adam" else None)
    return policy


def evaluate_episode(episode, policy, interaction="plan", visual=False):
    if interaction not in ("plan", "interactive"):
        raise ValueError("Unknown interaction mode")
    replies = []

    def ask():
        observation = episode.snapshot()
        if visual:
            observation["_images"] = episode_images(episode)
        # Callbacks receive public data only, never a mutable episode or query set.
        reply = policy(observation)
        replies.append(reply)
        return parse_completion(reply) if isinstance(reply, (str, list)) else reply

    if interaction == "plan":
        try:
            execute_plan(episode, ask(), finalize=False)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            episode.step({"op": "invalid_plan"})
    else:
        while not episode.done:
            try:
                action = ask()
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                action = {"op": "invalid_json"}
            episode.step(action)
    return {**episode.finish(), "replies": replies, "events": episode.events,
            "outer_usage": dict(getattr(policy, "usage", {}))}


def stats(records):
    if not records:
        raise ValueError("Empty meta evaluation")
    result = {"episodes": len(records)}
    for name in ("query_gain", "meta_return", "cost", "gradient_steps", "gradient_examples", "labels_used", "invalid_actions"):
        x = torch.tensor([r[name] for r in records], dtype=torch.float64)
        result[name] = {"mean": x.mean().item(), "ci95_half_width":
            1.96*x.std().item()/len(x)**0.5 if len(x)>1 else None}
    result["final_query_score"] = sum(r["final_query"]["score"] for r in records)/len(records)
    return result


def run(config, policy_factory, episodes=32, splits=("test_id",), seed_start=1000000, interaction="plan", visual=False):
    if episodes<1:
        raise ValueError("episodes must be positive")
    records = []
    families = episode_families(config)
    for split in splits:
        cfg = replace(config, split=split)
        for index in range(episodes):
            seed = seed_start+index
            family = families[index % len(families)]
            episode = create_episode(cfg, seed, family)
            outcome = evaluate_episode(episode, policy_factory(cfg), interaction, visual)
            records.append({"protocol": PROTOCOL, "case_id": f"{cfg.backend}:{split}:{family}:{seed}:h{cfg.hidden}",
                "scenario_digest": episode.fingerprint, "seed": seed, "split": split, "task": family,
                "backend": cfg.backend, "budget_caps": {"actions": cfg.action_budget,
                    "gradients": cfg.gradient_budget, "examples": cfg.example_budget, "labels": cfg.label_budget},
                "interaction": interaction, **outcome})
    groups = {}
    for record in records:
        groups.setdefault(record["split"]+"/"+record["task"], []).append(record)
    return {"protocol": PROTOCOL, "meta_env": asdict(config), "records": records,
            "summaries": {name: stats(rows) for name, rows in groups.items()}}


def write_run(report, output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path/"episodes.jsonl").write_text("\n".join(json.dumps(r) for r in report["records"])+"\n")
    (path/"summary.json").write_text(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2)+"\n")


def compare(left, right):
    a, b = {r["case_id"]: r for r in left}, {r["case_id"]: r for r in right}
    if not a or a.keys() != b.keys() or len(a)!=len(left) or len(b)!=len(right):
        raise ValueError("Meta comparisons require identical unique case IDs")
    differences = {"query_gain": [], "meta_return": []}
    for key in sorted(a):
        if any(a[key][k] != b[key][k] for k in ("protocol", "scenario_digest", "budget_caps")):
            raise ValueError(f"Mismatched meta task, initial model, data or budget: {key}")
        for row in (a[key], b[key]):
            if row["protocol"] != PROTOCOL or row["query_evaluations"] != 2:
                raise ValueError("Unsupported meta evaluation protocol")
            if not all(math.isfinite(row[k]) for k in ("query_gain", "cost", "meta_return")):
                raise ValueError("Nonfinite meta metrics")
            if abs(row["query_gain"]-row["cost"]-row["meta_return"])>1e-6:
                raise ValueError("Inconsistent cost accounting")
            if (row["actions_used"]>row["budget_caps"]["actions"] or row["gradient_steps"]>row["budget_caps"]["gradients"]
                    or row["labels_used"]>row["budget_caps"]["labels"]
                    or row["gradient_examples"]>row["budget_caps"]["examples"]):
                raise ValueError("Episode exceeded declared budgets")
        if abs(a[key]["initial_query"]["score"]-b[key]["initial_query"]["score"])>1e-6:
            raise ValueError("Initial meta models do not match")
        for metric in differences:
            differences[metric].append(b[key][metric]-a[key][metric])
    result = {"episodes": len(a)}
    for metric, values in differences.items():
        x = torch.tensor(values, dtype=torch.float64)
        result[metric] = {"mean_paired_difference": x.mean().item(),
            "ci95_half_width": 1.96*x.std().item()/len(x)**0.5 if len(x)>1 else None}
    return result


def llm_policy(model, processor, root_config, planning=True):
    tokenizer = getattr(processor, "tokenizer", processor)

    @torch.no_grad()
    def policy(observation):
        started = time.perf_counter()
        images = observation.pop("_images", None)
        chat = observation_messages(observation, planning)
        if images:
            chat[-1]["content"] = [*[{"type": "image", "image": im} for im in images],
                                    {"type": "text", "text": chat[-1]["content"]}]
        inputs = processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
            enable_thinking=root_config.get("enable_thinking", False), return_dict=True, return_tensors="pt").to(model.device)
        if inputs["input_ids"].shape[-1] > root_config.get("max_prompt_tokens", 4096):
            raise ValueError("Meta prompt exceeds configured context budget")
        output = model.generate(**inputs, do_sample=False,
            max_new_tokens=root_config.get("max_completion_length", 512),
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        policy.usage["calls"] += 1
        policy.usage["prompt_tokens"] += inputs["input_ids"].shape[-1]
        policy.usage["completion_tokens"] += output.shape[-1]-inputs["input_ids"].shape[-1]
        policy.usage["seconds"] += time.perf_counter()-started
        return text
    policy.usage = dict(calls=0, prompt_tokens=0, completion_tokens=0, seconds=0.)
    return policy
