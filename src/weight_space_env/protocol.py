"""Shared evaluation protocol for language editors and cheap reference editors."""
from dataclasses import asdict, replace
import hashlib
import json
import math

import torch

from .language import parse_completion
from .scenarios import split_seed
from .session import EditingSession
from .tasks import SCORING_REVISION

PROTOCOL = "weight-space-eval-v2"


def prepare_case(config, episode, seed_start=1000000, private_rollouts=128):
    if private_rollouts < 1:
        raise ValueError("private_rollouts must be positive")
    seed = seed_start+episode
    family = config.tasks[episode % len(config.tasks)]
    session = EditingSession(replace(config, tasks=(family,), seed=seed))
    rng = torch.Generator().manual_seed(split_seed(seed, "private:"+config.split))
    holdout = torch.rand(1, private_rollouts, 4, generator=rng)*2-1
    env = session.env
    representation = "symmetry" if config.permute_hidden or config.sign_symmetry else "original"
    digest = hashlib.sha256()
    digest.update((PROTOCOL+":"+SCORING_REVISION).encode())
    digest.update(json.dumps(asdict(env.config), sort_keys=True).encode())
    for tensor in (env.spec, env.context, env.probes, env.weights, holdout):
        if tensor is not None:
            digest.update(tensor.cpu().contiguous().numpy().tobytes())
    return session, holdout, {"protocol": PROTOCOL,
        "case_id": f"{config.suite}:{config.split}:{family}:{seed}:h{config.hidden}:{representation}",
        "scenario_digest": digest.hexdigest(), "score_revision": SCORING_REVISION,
        "seed": seed, "split": config.split, "task": family,
        "suite": config.suite, "hidden": config.hidden, "representation": representation,
        "edit_budget": config.edit_budget, "private_rollouts": private_rollouts}


@torch.no_grad()
def evaluate_case(session, holdout, metadata, editor):
    """Private evaluation samples are never passed to the editor callback."""
    env = session.env
    initial = env._score(env.weights, holdout).item()
    invalid, replies, public_scores = 0, [], [env.scores.item()]
    for _ in range(env.config.edit_budget):
        reply = editor(session)
        try:
            decoded = parse_completion(reply) if isinstance(reply, (str, list)) else reply
            session.edit(decoded)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            invalid += 1
            session.edit({"updates": []})
        replies.append(reply)
        public_scores.append(env.scores.item())
    final = env._score(env.weights, holdout).item()
    return {**metadata, "initial_private_score": initial, "final_private_score": final,
            "improvement": final-initial, "invalid_edits": invalid,
            "evaluations_used": env.steps+1, "public_scores": public_scores, "replies": replies}


def summarize(records):
    if not records:
        raise ValueError("Cannot summarize empty evaluation")
    result = {}
    for metric in ("initial_private_score", "final_private_score", "improvement"):
        values = torch.tensor([r[metric] for r in records], dtype=torch.float64)
        result[metric] = {"mean": values.mean().item(), "ci95_half_width":
            1.96*values.std(unbiased=True).item()/len(values)**0.5 if len(values)>1 else None}
    result["cases"] = len(records)
    result["invalid_fraction"] = sum(r["invalid_edits"] for r in records)/sum(r["edit_budget"] for r in records)
    return result


def paired_difference(left, right):
    """Reject mismatched tasks, initial policies, samples, and query budgets."""
    a = {r["case_id"]: r for r in left}
    b = {r["case_id"]: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys() or not a:
        raise ValueError("Paired evaluation requires identical, unique, nonempty case IDs")
    differences = []
    for key in sorted(a):
        if any(a[key][k] != b[key][k] for k in ("protocol", "scenario_digest", "edit_budget", "private_rollouts")):
            raise ValueError(f"Incompatible evaluation protocol for {key}")
        for record in (a[key], b[key]):
            if record["protocol"] != PROTOCOL or record["evaluations_used"] != record["edit_budget"]+1:
                raise ValueError(f"Invalid protocol/query accounting for {key}")
            if not all(math.isfinite(record[k]) for k in ("initial_private_score", "final_private_score", "improvement")):
                raise ValueError(f"Nonfinite scores for {key}")
            if abs(record["final_private_score"]-record["initial_private_score"]-record["improvement"]) > 1e-6:
                raise ValueError(f"Inconsistent score delta for {key}")
        if abs(a[key]["initial_private_score"]-b[key]["initial_private_score"]) > 1e-6:
            raise ValueError(f"Different initial behavior for {key}")
        differences.append(b[key]["final_private_score"]-a[key]["final_private_score"])
    x = torch.tensor(differences, dtype=torch.float64)
    return {"cases": len(x), "mean_final_score_difference": x.mean().item(),
            "ci95_half_width": 1.96*x.std().item()/len(x)**0.5 if len(x)>1 else None,
            "fraction_better": (x>1e-6).double().mean().item()}
