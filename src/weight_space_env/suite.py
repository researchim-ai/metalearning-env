"""Run procedural generalization benchmarks without downloading an LLM."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from .env import EnvConfig
from .grpo import env_config, load_config
from .protocol import PROTOCOL, evaluate_case, paired_difference, prepare_case, summarize
from .scenarios import controller_target

EDITORS = ("no_edit", "random", "fixed", "pd", "hillclimb")


def delta_reply(env, action):
    # JSON-compatible, finite weight deltas rather than normalized actions.
    delta = action.clamp(-1, 1)*env.config.edit_scale
    return {"updates": [{"index": i, "delta": float(v)} for i, v in enumerate(delta[0]) if abs(v)>1e-8]}


def reference_editor(name, seed):
    if name not in EDITORS:
        raise ValueError("Unknown editor")
    rng = torch.Generator().manual_seed(seed)
    best_weights, best_score = None, -float("inf")

    def edit(session):
        nonlocal best_weights, best_score
        env = session.env
        if name == "no_edit":
            return {"updates": []}
        if name == "random":
            action = torch.randn(env.weights.shape, generator=rng).tanh()
        elif name == "hillclimb":
            if env.scores.item() > best_score:
                best_weights, best_score = env.weights.clone(), env.scores.item()
            proposal = best_weights + torch.randn(env.weights.shape, generator=rng).tanh()*env.config.edit_scale
            # No free rollback: moving back towards a cached incumbent is also
            # bounded by the edit size and spends the next query.
            action = (proposal-env.weights)/env.config.edit_scale
        else:
            if name == "fixed":
                linear = torch.zeros(1, 10)
                linear[:, 0] = linear[:, 5] = -1.5
                linear[:, 2] = linear[:, 7] = -1.2
                target = env.layout.embed_linear(linear)
            else:
                target = controller_target(env.layout, env.weights, env.spec, env.context)
            action = (target.clamp(-env.config.weight_limit, env.config.weight_limit)-env.weights)/env.config.edit_scale
        return delta_reply(env, action)

    return edit


def run_suite(config, episodes=32, splits=("validation", "test_id", "test_ood"),
              editors=EDITORS, seed_start=1000000, private_rollouts=128, symmetry_pairs=False):
    if episodes < 1 or not editors or not splits:
        raise ValueError("Require positive episodes and nonempty editors/splits")
    if symmetry_pairs and not config.hidden:
        raise ValueError("Symmetry pairs require hidden policies")
    records = []
    for split in splits:
        for representation in ((False, True) if symmetry_pairs else (None,)):
            cfg = replace(config, split=split)
            if representation is not None:
                cfg = replace(cfg, permute_hidden=representation, sign_symmetry=representation)
            for name in editors:
                for episode in range(episodes):
                    session, holdout, metadata = prepare_case(cfg, episode, seed_start, private_rollouts)
                    record = evaluate_case(session, holdout, metadata,
                                           reference_editor(name, seed_start+episode+5000001))
                    records.append({**record, "editor": name})
    groups = {}
    for record in records:
        key = f"{record['split']}/h{record['hidden']}/{record['representation']}/{record['task']}/{record['editor']}"
        groups.setdefault(key, []).append(record)
    return {"protocol": PROTOCOL, "env_config": asdict(config),
            "summaries": {k: summarize(v) for k, v in groups.items()}, "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--hidden", type=int, help="Override inner hidden width for architecture transfer tests")
    p.add_argument("--episodes", type=int, default=32, help="cases per split and representation, balanced across families")
    p.add_argument("--splits", nargs="+", choices=("train", "validation", "test_id", "test_ood"),
                   default=["validation", "test_id", "test_ood"])
    p.add_argument("--editors", nargs="+", choices=EDITORS, default=list(EDITORS))
    p.add_argument("--seed-start", type=int, default=1000000)
    p.add_argument("--private-rollouts", type=int, default=128)
    p.add_argument("--symmetry-pairs", action="store_true")
    p.add_argument("--output-dir", default="runs/suite")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = env_config(load_config(args.config)) if args.config else EnvConfig(
        suite="generalization", hidden=8, initialization="repair", tasks=("reach", "stabilize"), edit_budget=12)
    if args.hidden is not None:
        cfg = replace(cfg, hidden=args.hidden)
    result = run_suite(cfg, args.episodes, tuple(args.splits), tuple(args.editors), args.seed_start,
                       args.private_rollouts, args.symmetry_pairs)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/"summary.json").write_text(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2)+"\n")
    for name in args.editors:
        (output/f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in result["records"] if r["editor"] == name)+"\n")
    print(json.dumps({"output_dir": str(output), "cases": len(result["records"]), "protocol": PROTOCOL}))


def compare_main():
    p = argparse.ArgumentParser(description="Compare matched base/SFT/GRPO or reference-editor JSONL files")
    p.add_argument("runs", nargs="+", help="label=path.jsonl; first run is the reference")
    p.add_argument("--output", default="runs/comparison.json")
    args = p.parse_args()
    if len(args.runs) < 2:
        p.error("Pass at least two label=path runs")
    runs = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        if name in runs:
            p.error("Run labels must be unique")
        runs[name] = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    baseline, *others = runs
    comparisons = {}
    for name in others:
        comparisons[name] = {"all": paired_difference(runs[baseline], runs[name])}
        cells = sorted({(r["split"], r["task"], r["representation"]) for r in runs[baseline]})
        for cell in cells:
            left = [r for r in runs[baseline] if (r["split"], r["task"], r["representation"]) == cell]
            right = [r for r in runs[name] if (r["split"], r["task"], r["representation"]) == cell]
            comparisons[name]["/".join(cell)] = paired_difference(left, right)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"reference": baseline, "comparisons": comparisons}, indent=2)+"\n")
    print(json.dumps({"output": str(output), "reference": baseline, "compared": others}))


if __name__ == "__main__":
    main()
