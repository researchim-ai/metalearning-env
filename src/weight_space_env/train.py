"""PPO on complete finite-budget weight-editing episodes."""
import argparse
import json
import time
from pathlib import Path

import torch

from .agent import Editor
from .env import EnvConfig, WeightSpaceBatch
from .tasks import TASKS


def advantages(rewards, values, gamma=1.0, lam=0.95):
    """Every column is one complete episode: final continuation value is zero."""
    result = torch.empty_like(rewards)
    gae = torch.zeros_like(rewards[0])
    next_value = torch.zeros_like(values[0])
    for t in reversed(range(rewards.shape[0])):
        gae = rewards[t] + gamma * next_value - values[t] + gamma * lam * gae
        result[t] = gae
        next_value = values[t]
    return result, result + values


def train(args):
    if min(args.updates, args.epochs, args.minibatch, args.width, args.threads) < 1:
        raise ValueError("training counts must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = EnvConfig(num_envs=args.num_envs, edit_budget=args.edit_budget,
                       rollouts=args.rollouts, inner_horizon=args.inner_horizon,
                       hidden=args.hidden, tasks=tuple(args.tasks), device=args.device, seed=args.seed,
                       suite=args.suite, initialization=args.initialization,
                       dense_features=args.dense_features, permute_hidden=args.permute_hidden,
                       sign_symmetry=args.sign_symmetry)
    env = WeightSpaceBatch(config)
    model_config = dict(observation_dim=env.observation_dim, action_dim=env.action_dim, width=args.width)
    model = Editor(**model_config).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({"env": env.config_dict(), "train": vars(args)}, indent=2))
    started = time.perf_counter()
    history = []
    for update in range(1, args.updates + 1):
        obs, _ = env.reset()
        observations, latents, logprobs, rewards, values = [], [], [], [], []
        with torch.no_grad():
            for _ in range(config.edit_budget):
                distribution = model.distribution(obs)
                latent = distribution.sample()
                observations.append(obs)
                latents.append(latent)
                logprobs.append(distribution.log_prob(latent).sum(-1))
                values.append(model.value(obs))
                obs, reward, _, _ = env.step(latent.tanh())
                rewards.append(reward * 10)  # fixed scale; raw environment reward is unchanged
            adv, returns = advantages(torch.stack(rewards), torch.stack(values))
            flat_obs = torch.cat(observations)
            flat_actions = torch.cat(latents)
            old_logprobs = torch.cat(logprobs)
            adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            returns = returns.flatten()
        count = len(flat_obs)
        stop = False
        for _ in range(args.epochs):
            for indices in torch.randperm(count, device=args.device).split(args.minibatch):
                dist = model.distribution(flat_obs[indices])
                logprob = dist.log_prob(flat_actions[indices]).sum(-1)
                logratio = logprob - old_logprobs[indices]
                ratio = logratio.exp()
                with torch.no_grad():
                    kl = ((ratio - 1) - logratio).mean()
                if kl > 0.03:
                    stop = True
                    break
                policy_loss = torch.maximum(-adv[indices]*ratio,
                    -adv[indices]*ratio.clamp(0.8, 1.2)).mean()
                value_loss = (model.value(flat_obs[indices])-returns[indices]).square().mean()
                # Latent Gaussian entropy is an exploration proxy, not tanh entropy.
                loss = policy_loss + 0.5*value_loss - args.entropy*dist.entropy().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
            if stop:
                break
        record = {"update": update, "outer_steps": update*count,
                  "initial_score": env.initial_scores.mean().item(),
                  "final_score": env.scores.mean().item(),
                  "improvement": (env.scores-env.initial_scores).mean().item(),
                  "outer_steps_per_second": update*count/(time.perf_counter()-started)}
        history.append(record)
        if update == 1 or update % args.log_every == 0 or update == args.updates:
            print(json.dumps(record), flush=True)
    checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "model_config": model_config, "env_config": env.config_dict(),
                  "train_config": vars(args), "updates": args.updates}
    torch.save(checkpoint, output / "editor.pt")
    (output / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in history)+"\n")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--edit-budget", type=int, default=8)
    p.add_argument("--rollouts", type=int, default=16)
    p.add_argument("--inner-horizon", type=int, default=24)
    p.add_argument("--hidden", type=int, default=0, help="inner policy hidden width; 0 = linear")
    p.add_argument("--suite", choices=("legacy", "generalization"), default="legacy")
    p.add_argument("--initialization", choices=("random", "repair", "mixed"), default="random")
    p.add_argument("--dense-features", action="store_true")
    p.add_argument("--permute-hidden", action="store_true")
    p.add_argument("--sign-symmetry", action="store_true")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.001)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--output", default="runs/default")
    train(p.parse_args())


if __name__ == "__main__":
    main()
