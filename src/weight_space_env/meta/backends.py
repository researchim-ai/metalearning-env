"""Episode backend registry; existing control tasks implement the same contract."""
import copy
from dataclasses import asdict
import hashlib
import json
from typing import Protocol

import torch

from ..env import EnvConfig
from ..session import EditingSession
from ..tasks import SCORING_REVISION
from .config import MetaConfig
from .session import MetaSession
from .tasks import rng


class Episode(Protocol):
    config: MetaConfig
    family: str
    fingerprint: str
    done: bool
    actions_used: int
    events: list

    def snapshot(self) -> dict: ...
    def step(self, action: dict) -> dict: ...
    def finish(self) -> dict: ...
    def clone(self) -> "Episode": ...


BACKENDS = {}


def register_backend(name, factory):
    if name in BACKENDS:
        raise ValueError(f"Backend already registered: {name}")
    BACKENDS[name] = factory


def create_episode(config=MetaConfig(), seed=None, family=None):
    if config.backend == "mixture":
        from .mixture import create_mixture
        return create_mixture(config,config.seed if seed is None else seed,family)
    if config.backend == "continual_harness" and config.backend not in BACKENDS:
        from .continual import ContinualHarnessEpisode
        register_backend("continual_harness",ContinualHarnessEpisode)
    if config.backend == "harness" and config.backend not in BACKENDS:
        from .harness import HarnessEpisode
        register_backend("harness", HarnessEpisode)
    if config.backend == "repair_lab" and config.backend not in BACKENDS:
        from .repair_lab import RepairLab
        register_backend("repair_lab",RepairLab)
    if config.backend == "inner_rl" and config.backend not in BACKENDS:
        from .inner_rl import InnerRLEpisode
        register_backend("inner_rl", InnerRLEpisode)
    if config.backend == "stream_memory" and config.backend not in BACKENDS:
        from .stream_memory import StreamMemoryEpisode
        register_backend("stream_memory", StreamMemoryEpisode)
    if config.backend == "agent" and config.backend not in BACKENDS:
        from .agent_session import AgentEpisode
        register_backend("agent",AgentEpisode)
    if config.backend == "llm_student" and config.backend not in BACKENDS:
        from .llm_session import LLMStudentEpisode
        register_backend("llm_student", LLMStudentEpisode)
    if config.backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {config.backend}; registered: {tuple(BACKENDS)}")
    return BACKENDS[config.backend](config, config.seed if seed is None else seed, family)


def episode_families(config):
    if config.backend == "policy_repair":
        return tuple(config.policy_env.get("tasks", ("reach", "stabilize")))
    return tuple(config.families)


class PolicyRepairEpisode:
    """Control trajectories as support, public rollouts as feedback, fresh rollouts as query."""
    def __init__(self, config, seed, family=None):
        self.config = config
        base = dict(suite="generalization", hidden=8, initialization="repair", dense_features=True,
                    tasks=("reach", "stabilize"))
        base.update(config.policy_env)
        if family is not None:
            base["tasks"] = (family,)
        base.update(num_envs=1, device="cpu", seed=seed, split=config.split, edit_budget=config.action_budget)
        self.session = EditingSession(EnvConfig(**base))
        self.family = self.session.snapshot()["task"]
        self.initial_weights = self.session.env.weights.clone()
        self._query = torch.rand(1, config.query_size, 4, generator=rng(seed, config.split, "query"))*2-1
        self.initial_feedback = {"score": self.session.env.scores.item()}
        self.actions_used = self.gradient_steps = self.labels_used = self.invalid_actions = 0
        self.total_cost = 0.
        self.done, self.events, self._result = False, [], None
        digest = hashlib.sha256(("meta-policy-repair-v1:"+SCORING_REVISION).encode())
        digest.update(json.dumps(asdict(config), sort_keys=True).encode())
        digest.update(json.dumps(asdict(self.session.env.config), sort_keys=True).encode())
        for tensor in (self.initial_weights, self._query, self.session.env.probes,
                       self.session.env.spec, self.session.env.context):
            if tensor is not None:
                digest.update(tensor.contiguous().numpy().tobytes())
        self.fingerprint = digest.hexdigest()

    def clone(self):
        return copy.deepcopy(self)

    def images(self):
        from ..render import render_observation
        return [render_observation(self.session)]

    def snapshot(self):
        source = self.session.snapshot()
        return {"task": self.family, "description": source["objective"], "kind": "control",
            "model": source["policy"], "task_spec": source["task_spec"],
            "support": source["behavior"], "feedback": {"score": source["score"]},
            "budgets": {"actions_remaining": self.config.action_budget-self.actions_used,
                        "gradient_steps_remaining": 0, "training_examples_remaining": 0, "labels_remaining": 0},
            "costs": {"total": self.total_cost, "per_action": self.config.action_cost},
            "done": self.done, "actions": {"allowed": [op for op in ("edit", "stop") if op in self.config.allowed_ops],
                "edit": {"op": "edit", **{k: v for k, v in source["edit_contract"].items() if k != "format"},
                         "updates": [{"index": 0, "delta": 0.1}]}, "stop": {"op": "stop"}}}

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode ended")
        env = self.session.env
        before, cost = env.scores.item(), self.total_cost
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        valid, error = True, None
        try:
            if not isinstance(action, dict) or action.get("op") not in self.config.allowed_ops:
                raise ValueError("Unknown or disabled operation")
            if action.get("op") == "stop" and set(action) == {"op"}:
                self.done = True
            elif action.get("op") == "edit" and set(action) == {"op", "updates"}:
                _, reward, _, _ = env.step(self.session.action_from_reply({"updates": action["updates"]}))
                self.total_cost += max(0., env.scores.item()-before-reward.item())
            else:
                raise ValueError("Control backend supports edit and stop only")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            valid, error = False, str(exc)[:200]
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
            env.step(torch.zeros_like(env.weights))
        self.done = self.done or self.actions_used >= self.config.action_budget
        event = {"valid": valid, "error": error, "feedback": {"score": env.scores.item()},
            "reward": env.scores.item()-before-(self.total_cost-cost), "done": self.done,
            "budgets": {"actions_remaining": self.config.action_budget-self.actions_used,
                        "gradient_steps_remaining": 0, "training_examples_remaining": 0, "labels_remaining": 0}}
        self.events.append(copy.deepcopy(event))
        return event

    @torch.no_grad()
    def finish(self):
        self.done = True
        if self._result is None:
            env = self.session.env
            initial, final = env._score(self.initial_weights, self._query).item(), env._score(env.weights, self._query).item()
            self._result = {"initial_query": {"score": initial}, "final_query": {"score": final},
                "query_gain": final-initial, "meta_return": final-initial-self.total_cost,
                "cost": self.total_cost, "actions_used": self.actions_used, "gradient_steps": 0, "gradient_examples": 0,
                "labels_used": 0, "invalid_actions": self.invalid_actions,
                "feedback_evaluations": env.steps+1, "query_evaluations": 2}
        return copy.deepcopy(self._result)


register_backend("supervised", MetaSession)
register_backend("policy_repair", PolicyRepairEpisode)
