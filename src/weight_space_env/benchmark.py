import argparse
import json
import time

import torch

from .env import EnvConfig, WeightSpaceBatch
from .tasks import TASKS


def main():
    p = argparse.ArgumentParser(description="Measure evaluation-inclusive outer edit throughput")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = p.parse_args()
    if args.episodes <= 0:
        p.error("episodes must be positive")
    torch.set_num_threads(args.threads)
    env = WeightSpaceBatch(EnvConfig(num_envs=args.num_envs, device=args.device, tasks=tuple(args.tasks)))
    action = torch.zeros(args.num_envs, env.action_dim, device=args.device)

    def episode():
        env.reset()
        for _ in range(env.config.edit_budget):
            env.step(action)

    for _ in range(3):
        episode()
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(args.episodes):
        episode()
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    print(json.dumps({"device": args.device, "threads": args.threads, "num_envs": args.num_envs,
                      "tasks": args.tasks, "seconds": elapsed,
                      "outer_edits_per_second": args.episodes*args.num_envs*env.config.edit_budget/elapsed,
                      "policy_evaluations_per_second": args.episodes*args.num_envs*(env.config.edit_budget+1)/elapsed,
                      "torch": torch.__version__}, indent=2))


if __name__ == "__main__":
    main()
