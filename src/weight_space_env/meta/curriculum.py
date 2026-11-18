"""Train-only adaptive task scheduling with a uniform sampling floor.

Uses between-candidate *quality* spread and changes in quality, not format/cost
variance. State and a private RNG are checkpointed; no test scores are ingested.
This is a small task-cell scheduler, not a reproduction of ADS.
"""
from dataclasses import replace
import copy
import math
import random

RESOURCE_LIMITS = {"evaluation_budget": (0, 32), "training_token_budget": (1, None)}


def expand_cells(cells, profiles=None):
    """Explicit Cartesian product; profile identity is reporting-only metadata."""
    if not profiles:
        return copy.deepcopy(cells)
    names = [p["name"] for p in profiles]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Budget profiles need unique nonempty names")
    result = []
    for cell in cells:
        for profile in profiles:
            if set(profile) - {"name", "overrides", "resource_limits"}:
                raise ValueError("Budget profiles may only change resource budgets")
            if set(profile.get("overrides", {})) - {"action_budget", "gradient_budget", "example_budget", "label_budget"}:
                raise ValueError("Budget profiles may only change resource budgets")
            result.append({**copy.deepcopy(cell), "name": cell["name"]+"@"+profile["name"],
                "budget_profile": profile["name"],
                "seed_group": cell.get("seed_group", cell["name"]),
                "overrides": {**cell.get("overrides", {}), **profile.get("overrides", {})},
                "resource_limits": {**cell.get("resource_limits", {}), **profile.get("resource_limits", {})}})
    return result


def expand_noise_cells(cells, profiles=None):
    """Vary public support corruption while retaining latent-task seeds."""
    if not profiles:
        return copy.deepcopy(cells)
    names = [p.get("name") for p in profiles]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Noise profiles need unique nonempty names")
    result = []
    for profile in profiles:
        noise = profile.get("support_noise")
        if set(profile) != {"name", "support_noise"} or type(noise) not in (int, float) or not math.isfinite(noise) or not 0 <= noise <= 1:
            raise ValueError("Noise profiles require support_noise in [0,1]")
    for cell in cells:
        for profile in profiles:
            result.append({**copy.deepcopy(cell), "name": cell["name"]+"~"+profile["name"],
                "noise_profile": profile["name"], "seed_group": cell.get("seed_group", cell["name"]),
                "backend_options": {**cell.get("backend_options", {}), "support_noise": profile["support_noise"]}})
    return result


def cell_config(config,cell):
    overrides = cell.get("overrides",{})
    options = {**config.backend_options,**cell.get("backend_options",{})}
    limits = cell.get("resource_limits", {})
    backend = cell["family"].split("/")[0] if config.backend == "mixture" else config.backend
    if "noise_profile" in cell and backend not in ("llm_student", "harness", "continual_harness"):
        raise ValueError("Noise profiles require a text student backend")
    if limits and backend not in ("harness", "continual_harness"):
        raise ValueError("Resource limits currently require a harness backend")
    for key, value in limits.items():
        if key not in RESOURCE_LIMITS:
            raise ValueError("Unsupported curriculum resource limit")
        low, high = RESOURCE_LIMITS[key]
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f"Invalid curriculum resource limit: {key}")
    # Shared options intentionally override the selected child's spec, matching
    # existing difficulty overrides. Each cell instantiates only its own family.
    options.update(limits)
    if config.backend == "mixture" and overrides:
        # A cell explicitly changes the selected child's budget, rather than
        # merely changing root defaults that its backend spec would overwrite.
        backend = cell["family"].split("/")[0]
        specs = copy.deepcopy(options["backends"])
        specs[backend] = {**specs[backend],**overrides}
        options["backends"] = specs
    return replace(config,**overrides,backend_options=options)


class TaskCurriculum:
    def __init__(self,config,settings=None,seed=0,families=None):
        self.config,self.settings = config,dict(settings or {})
        self.enabled = self.settings.get("enabled",False)
        if self.enabled and config.split != "train":
            raise ValueError("Adaptive curriculum only accepts train tasks")
        self.floor = self.settings.get("uniform_fraction",0.3)
        self.decay = self.settings.get("ema_decay",0.9)
        self.threshold = self.settings.get("quality_spread_floor",0.005)
        self.progress_weight = self.settings.get("progress_weight",0.)
        if not 0 <= self.floor <= 1 or not 0 <= self.decay < 1 or not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Invalid curriculum smoothing/floor")
        if not math.isfinite(self.progress_weight) or self.progress_weight < 0:
            raise ValueError("Invalid curriculum progress weight")
        available = tuple(families or config.families)
        base_cells = expand_noise_cells(self.settings.get("cells") or [{"name":family,"family":family} for family in available],
                                        self.settings.get("noise_profiles"))
        self.cells = expand_cells(base_cells,
                                 self.settings.get("budget_profiles"))
        names = [c["name"] for c in self.cells]
        if not names or len(set(names)) != len(names):
            raise ValueError("Curriculum cells need unique names")
        for cell in self.cells:
            if cell["family"] not in available:
                raise ValueError("Curriculum family is not configured")
            if set(cell.get("overrides",{}))-{"support_size","pool_size","feedback_size","query_size","gradient_budget","example_budget","label_budget","action_budget"}:
                raise ValueError("Unsupported curriculum override")
            if set(cell.get("backend_options",{}))-{"difficulty","fact_count","support_noise"}:
                raise ValueError("Curriculum may vary task difficulty, not student identity or scoring")
            replace(config,**cell.get("overrides",{}))  # early validation
            cell_config(config, cell)
        self.rng = random.Random(seed)
        self.count = 0
        self.stats = {name:{"visits":0,"quality":0.,"priority":1.} for name in names}

    def probabilities(self):
        weights = [max(0.001,self.stats[c["name"]]["priority"]) for c in self.cells]
        total,n = sum(weights),len(weights)
        return [self.floor/n+(1-self.floor)*w/total for w in weights]

    def sample(self):
        # Visit every cell before adaptive scheduling can suppress an unseen task.
        if not self.enabled or self.count < len(self.cells):
            cell = self.cells[self.count % len(self.cells)]
        else:
            cell = self.rng.choices(self.cells,weights=self.probabilities(),k=1)[0]
        self.count += 1
        cfg = cell_config(self.config,cell)
        return cell["name"],cell["family"],cfg

    def observe(self,name,qualities):
        if not qualities or any(not math.isfinite(v) or not -2 <= v <= 1 for v in qualities):
            raise ValueError("Curriculum requires finite quality, excluding resource penalties")
        state = self.stats[name]
        mean = sum(qualities)/len(qualities)
        variance = sum((q-mean)**2 for q in qualities)/len(qualities)
        spread = math.sqrt(variance)
        progress = abs(mean-state["quality"]) if state["visits"] else 0.
        # Fresh latent tasks make changes in cell means a noisy drift proxy,
        # not a matched-task learning-progress estimate. Disabled by default.
        signal = max(0.,spread-self.threshold)+self.progress_weight*progress
        state["priority"] = (self.decay*state["priority"]+(1-self.decay)*signal) if state["visits"] else signal
        state["quality"] = self.decay*state["quality"]+(1-self.decay)*mean if state["visits"] else mean
        state["visits"] += 1

    def state_dict(self):
        return {"stats":copy.deepcopy(self.stats),"count":self.count,"rng":self.rng.getstate()}

    def load_state_dict(self,state):
        if set(state["stats"]) != set(self.stats):
            raise ValueError("Checkpoint curriculum cells changed")
        for value in state["stats"].values():
            if value["visits"] < 0 or any(not math.isfinite(value[k]) for k in ("quality","priority")):
                raise ValueError("Invalid curriculum checkpoint")
        self.stats = copy.deepcopy(state["stats"])
        self.count = state["count"]
        self.rng.setstate(state["rng"])
