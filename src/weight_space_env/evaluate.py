"""Paired baselines on fresh tasks and private, unseen rollout initial states."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .agent import load_editor
from .env import EnvConfig, WeightSpaceBatch
from .tasks import TASKS
from .scenarios import controller_target


def summary(x):
    return {"mean": x.mean().item(), "ci95_half_width":
            1.96*x.std(unbiased=False).item()/len(x)**0.5}


@torch.no_grad()
def evaluate(model, config, seed=1000000, holdout_rollouts=128):
    if holdout_rollouts <= 0:
        raise ValueError("holdout_rollouts must be positive")
    result = {}
    for family in config.tasks:
        cfg = replace(config, tasks=(family,), seed=seed)
        rng = torch.Generator(device=config.device).manual_seed(seed + 12345)
        holdout = torch.rand(config.num_envs, holdout_rollouts, 4,
                             generator=rng, device=config.device)*2-1
        task_result = {}
        modes = ["no_edit", "random", "ppo"]
        if config.hidden == 0 or config.hidden >= 4:
            modes.append("scripted")
        for mode in modes:
            env = WeightSpaceBatch(cfg)
            obs, _ = env.reset()
            initial = env._score(env.weights, holdout)
            # Distinct RNG leaves task sampling and private evaluation probes untouched.
            action_rng = torch.Generator(device=config.device).manual_seed(seed + 56789)
            for _ in range(config.edit_budget):
                if mode == "no_edit":
                    action = torch.zeros_like(env.weights)
                elif mode == "random":
                    action = torch.randn(env.weights.shape, generator=action_rng,
                                         device=config.device).tanh()
                elif mode == "ppo":
                    action = model(obs)
                else:
                    # Positive control, uses the public task specification, no gradients.
                    target = controller_target(env.layout, env.weights, env.spec, env.context)
                    action = ((target-env.weights)/config.edit_scale).clamp(-1, 1)
                obs, _, _, _ = env.step(action)
            final = env._score(env.weights, holdout)
            task_result[mode] = {"initial": summary(initial), "final": summary(final),
                                 "paired_improvement": summary(final-initial),
                                 "fraction_improved": ((final-initial)>1e-6).float().mean().item()}
        result[family] = task_result
    return {"seed": seed, "tasks_per_family": config.num_envs,
            "private_rollouts": holdout_rollouts, "edit_budget": config.edit_budget,
            "selection": "final weights; private rollouts never enter editor observations or rewards",
            "metrics": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--holdout-rollouts", type=int, default=128)
    p.add_argument("--seed", type=int, default=1000000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output")
    p.add_argument("--split", choices=("train", "validation", "test_id", "test_ood"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, checkpoint = load_editor(args.checkpoint, args.device)
    cfg = EnvConfig(**{**checkpoint["env_config"], "num_envs": args.num_envs, "device": args.device})
    if args.split:
        cfg = replace(cfg, split=args.split)
    result = evaluate(model, cfg, args.seed, args.holdout_rollouts)
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if args.output:
        Path(args.output).write_text(serialized+"\n")


if __name__ == "__main__":
    main()
