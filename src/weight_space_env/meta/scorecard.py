"""Hierarchical evaluation: equal cells within families, equal families per split."""
import math
import hashlib
import json
from collections import defaultdict

import numpy as np


METRICS = ("search_proposals","search_committed","search_found_gain","search_best_selected","valid_choice","choice_tie","lower_loss_choice","archive_reads","archive_exposed","research_experiments","research_adoptions","research_tokens",
           "last_direct_score","last_direct_gain","last_direct_exact_match",
           "last_two_hop_score","last_two_hop_gain","last_two_hop_exact_match",
           "last_repair_gap", "initial_damage", "meta_return", "weighted_query_auc", "last_query_score", "adaptation_gain",
           "weighted_query_gain", "weighted_utility_gain", "invalid_actions", "gradient_steps", "gradient_examples",
           "cost", "last_query_exact_match", "weighted_exact_match_auc",
           "weighted_retention_penalty", "last_mean_forgetting", "last_backward_transfer", "last_task_coverage")


def _uncertainty(buckets, samples, seed, clusters):
    """Stratified case bootstrap conditional on the observed families/cells.

    Resample complete trials, never their correlated inner episodes. Singleton
    strata cannot estimate sampling uncertainty, so suppress the entire interval.
    """
    sizes = [len(v) for cells in buckets.values() for v in cells.values()]
    result = {"method": "stratified_case_percentile_bootstrap", "confidence": .95,
              "samples": samples, "seed": seed, "min_cases_per_cell": min(sizes),
              "status": "ok" if min(sizes) >= 2 else "insufficient_cases",
              "ci95": None}
    if min(sizes) < 2:
        return result
    macro = np.zeros(samples)
    for family in sorted(buckets):
        cells = buckets[family]
        for cell in sorted(cells):
            values = np.asarray(cells[cell], dtype=np.float64)
            # Matched profile cells share seeds and must share bootstrap draws;
            # otherwise correlated variants falsely increase effective sample size.
            identity = [seed, family, clusters[family][cell]]
            digest = hashlib.sha256(json.dumps(identity).encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
            # Bound temporary storage even for large evaluation sets.
            for start in range(0, samples, 64):
                end = min(start + 64, samples)
                draws = rng.integers(len(values), size=(end-start, len(values)))
                macro[start:end] += values[draws].mean(axis=1) / len(cells) / len(buckets)
    result["ci95"] = np.quantile(macro, [.025, .975]).tolist()
    return result


def scorecard(records, expected_families=(), expected_cells=(), *, bootstrap_samples=2000, bootstrap_seed=0):
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer >= 100")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int) or bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    groups = defaultdict(list)
    seen = set()
    for row in records:
        if row["case_id"] in seen:
            raise ValueError("Scorecard requires unique case IDs")
        seen.add(row["case_id"])
        groups[row["split"]].append(row)
    result = {}
    for split, rows in sorted(groups.items()):
        families = sorted({r["task"] for r in rows})
        cells = {r.get("cell") for r in rows if "cell" in r}
        missing_families = sorted(set(expected_families) - set(families))
        missing_cells = sorted(set(expected_cells) - cells)
        summary = {"cases": len(rows), "families": families,
                   "missing_families": missing_families, "missing_cells": missing_cells,
                   "coverage_complete": not missing_families and not missing_cells,
                   "metrics": {}}
        for metric in METRICS:
            buckets = defaultdict(lambda: defaultdict(list))
            clusters = defaultdict(lambda: defaultdict(list))
            for row in sorted(rows, key=lambda r: r["case_id"]):
                if metric in row:
                    value = row[metric]
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite scorecard metric: {metric}")
                    buckets[row["task"]][row.get("cell", "default")].append(value)
                    clusters[row["task"]][row.get("cell", "default")].append(row.get("seed", row["case_id"]))
            if not buckets:
                continue
            means = {family: sum(sum(v)/len(v) for v in cell.values())/len(cell)
                     for family, cell in buckets.items()}
            metric_cells = {cell for cells in buckets.values() for cell in cells}
            summary["metrics"][metric] = {
                "macro_mean": sum(means.values())/len(means),
                "min_family_mean": min(means.values()),
                "max_family_mean": max(means.values()),
                "family_means": means,
                "families": len(means),
                "cases": sum(len(v) for c in buckets.values() for v in c.values()),
                "missing_families": sorted(set(expected_families) - buckets.keys()),
                "missing_cells": sorted(set(expected_cells) - metric_cells),
                "uncertainty": _uncertainty(buckets, bootstrap_samples, bootstrap_seed, clusters),
            }
        result[split] = summary
    return result


def paired_scorecard(left, right, *, bootstrap_samples=2000, bootstrap_seed=0):
    # Reuse the strict task, resource, reward and accounting checks.
    from .trial_evaluation import compare
    compare(left, right)
    reference = {r["case_id"]: r for r in left}
    deltas = []
    for row in right:
        old = reference[row["case_id"]]
        if (old["split"], old["task"], old.get("cell")) != (row["split"], row["task"], row.get("cell")):
            raise ValueError("Paired scorecard grouping does not match")
        if any((k in row) != (k in old) for k in METRICS):
            raise ValueError("Optional metrics must match for each paired case")
        delta = {k: row[k] for k in ("case_id", "split", "task", "cell", "seed") if k in row}
        delta.update({k: row[k]-old[k] for k in METRICS if k in row and k in old})
        deltas.append(delta)
    balanced = scorecard(deltas, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    for split, summary in balanced.items():
        for metric, stats in summary["metrics"].items():
            values = [row[metric] for row in deltas if row["split"] == split and metric in row]
            stats["paired_case_fractions"] = {
                "positive": sum(v > 0 for v in values)/len(values),
                "zero": sum(v == 0 for v in values)/len(values),
                "negative": sum(v < 0 for v in values)/len(values),
            }
    return {"direction": "candidate_minus_reference", "by_split": balanced}
