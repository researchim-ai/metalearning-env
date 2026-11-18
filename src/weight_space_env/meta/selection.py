"""Validation-only selection inspired by Meta-TTL's balanced improvement score."""
import math
import statistics


class BalancedSelector:
    """Shared per-case histories; normalize BOTH candidates by the same scale.

    We macro-average families to avoid count imbalance, and floor the standard
    deviation for short/constant histories. These are explicit stabilizations
    beyond the original task-average BIS formula.
    """
    def __init__(self, history=None, std_floor=0.05):
        if not math.isfinite(std_floor) or std_floor<=0:
            raise ValueError("std_floor must be positive")
        self.history = {k:list(v) for k,v in (history or {}).items()}
        self.std_floor = std_floor

    def compare(self, expert, candidate, update=True):
        a, b = {r["case_id"]:r for r in expert}, {r["case_id"]:r for r in candidate}
        if not a or a.keys()!=b.keys() or len(a)!=len(expert) or len(b)!=len(candidate):
            raise ValueError("BIS requires identical unique validation cases")
        families = {}
        pending = {}
        for key in sorted(a):
            left, right = a[key], b[key]
            if left["split"]!="validation" or right["split"]!="validation":
                raise ValueError("Checkpoint selection is allowed on validation only")
            if any(left[k]!=right[k] for k in ("protocol", "scenario_digest", "budget_caps", "trial_episodes")):
                raise ValueError("Mismatched validation tasks/budgets")
            x, y = left["weighted_query_auc"], right["weighted_query_auc"]
            if not all(math.isfinite(v) and 0<=v<=1 for v in (x,y)):
                raise ValueError("W-AUC must be finite and in [0,1]")
            history_key = f"{key}:{left['scenario_digest']}:k{left['trial_episodes']}"
            history = self.history.get(history_key, [])
            if not all(math.isfinite(v) and 0<=v<=1 for v in history):
                raise ValueError("Invalid validation history")
            scale = max(self.std_floor, statistics.pstdev(history) if len(history)>1 else 0.)
            families.setdefault(left["task"], []).append((y-x)/scale)
            pending[history_key] = [*history, x, y]
        per_family = {name:sum(v)/len(v) for name,v in families.items()}
        bis = sum(per_family.values())/len(per_family)
        if update:
            self.history.update(pending)
        return {"balanced_improvement_score": bis, "accept_candidate": bis>0,
                "families": per_family, "cases": len(a), "std_floor": self.std_floor}
