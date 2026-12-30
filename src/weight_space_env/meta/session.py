"""Budgeted learn-to-learn episodes with support/feedback/query separation."""
import copy
from dataclasses import asdict
import hashlib
import json
import math

import torch

from .config import MetaConfig
from .learner import MLPLearner
from .tasks import Dataset, rng, sample_task

SYSTEM = ("Adapt the provided small model to a new task using its support examples and feedback. "
          "Hidden query examples measure generalization and are never available as training data. "
          "Return one JSON object {\"plan\":[action,...]} for a complete adaptation plan. "
          "Actions execute in order; label requests append examples to support. "
          "Respect all budgets. Plans do not receive intermediate feedback during generation. "
          "Prefer useful adaptation with few gradient steps and label requests. No executable code.")


def finite_number(value, low, high, name):
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low},{high}]")
    return float(value)


class MetaSession:
    """Interactive state; only snapshot()/step() output is sent to the editor.

    finish() is a terminal evaluation boundary. Query labels/metrics never enter
    intermediate snapshots. Inner optimizers can use support examples only.
    """
    def __init__(self, config=MetaConfig(), seed=None, family=None):
        self.config = config
        self.rules = config.backend_options.get("optimizer_rules", False)
        if type(self.rules) is not bool:
            raise ValueError("optimizer_rules must be boolean")
        self.seed = config.seed if seed is None else seed
        self.task = sample_task(config, self.seed, family)
        self.family = self.task.family
        self.learner = MLPLearner(config, rng(self.seed, config.split, "learner"))
        self.support = Dataset(self.task.support.x.clone(), self.task.support.y.clone())
        self.revealed = set()
        self.actions_used = self.gradient_steps = self.gradient_examples = self.labels_used = self.invalid_actions = 0
        self.total_cost = 0.0
        self.done = False
        self.events = []
        self.history = []
        self.feedback = self._feedback()
        self.initial_feedback = dict(self.feedback)
        self._result = None
        digest = hashlib.sha256(b"meta-session-v1")
        digest.update(json.dumps(asdict(config), sort_keys=True).encode())
        for data in (self.task.support, self.task.pool, self.task.feedback, self.task.query):
            for tensor in (data.x, data.y):
                digest.update(tensor.contiguous().numpy().tobytes())
        digest.update(self.learner.initial_weights.numpy().tobytes())
        self.fingerprint = digest.hexdigest()

    @torch.no_grad()
    def _feedback(self):
        return self.task.metrics(self.learner.forward(self.task.feedback.x), self.task.feedback.y)

    def clone(self):
        return copy.deepcopy(self)

    def budgets(self):
        return {"actions_remaining": self.config.action_budget-self.actions_used,
                "gradient_steps_remaining": self.config.gradient_budget-self.gradient_steps,
                "training_examples_remaining": self.config.example_budget-self.gradient_examples,
                "labels_remaining": self.config.label_budget-self.labels_used}

    @torch.no_grad()
    def snapshot(self):
        available = [i for i in range(len(self.task.pool.x)) if i not in self.revealed]
        obs = {"task": self.family, "description": self.task.description, "kind": self.task.kind,
            "model": self.learner.snapshot(),
            "support": {"indices": list(range(len(self.support.x))), "inputs": self.support.x.tolist(),
                        "labels": self.support.y.tolist(),
                        "loss": self.task.loss(self.learner.forward(self.support.x), self.support.y).item()},
            "unlabeled_pool": {"ids": available, "inputs": self.task.pool.x[available].tolist()},
            "feedback": dict(self.feedback), "budgets": self.budgets(), "done": self.done,
            "recent_history": copy.deepcopy(self.history[-3:]),
            "costs": {"total": self.total_cost, "per_action": self.config.action_cost,
                      "per_gradient_step": self.config.gradient_cost, "per_label": self.config.label_cost,
                      "invalid": self.config.invalid_cost},
            "actions": {"allowed": list(self.config.allowed_ops),
                "edit": {"op": "edit", "updates": [{"index": 0, "delta": 0.1}],
                         "max_abs_delta": self.config.edit_scale, "weight_limit": self.config.weight_limit},
                "train": {"op": "train", "steps": 4, "lr": 0.03, "optimizer": "adam",
                          "scope": "all", "optimizers": ["sgd", "adam"], "scopes": ["all", "head"],
                          "lr_range": [1e-5, 1.0], "weight_decay_range": [0.0, 0.1],
                          "defaults": {"steps": 4, "lr": 0.03, "optimizer": "sgd", "scope": "all", "weight_decay": 0},
                          "note": "Optional indices select current support rows. Each step spends len(indices) training examples. weight_decay defaults to zero."},
                "label": {"op": "label", "ids": [0], "note": "Reveal pool labels once; examples append to support in the supplied order."},
                "reset": {"op": "reset", "note": "Restore initial weights and clear optimizer state; spent budgets are not refunded."},
                "stop": {"op": "stop"}}}

        if self.rules:
            from .optimizer_rules import CONTRACT
            obs["actions"]["train"]["optimizers"].append("rule")
            obs["actions"]["optimizer_rule"] = copy.deepcopy(CONTRACT)
            obs["diagnostics"] = copy.deepcopy(self.learner.diagnostics)
        return obs

    def _apply(self, action):
        if (not isinstance(action, dict) or action.get("op") not in self.config.allowed_ops
                or action.get("op") not in ("edit", "train", "label", "reset", "stop")):
            raise ValueError("Unknown or disabled operation")
        op = action["op"]
        if op == "train":
            if set(action)-{"op", "steps", "lr", "optimizer", "scope", "indices", "weight_decay", "rule"}:
                raise ValueError("Unknown train arguments")
            steps = action.get("steps", 4)
            if type(steps) is not int or not 1 <= steps <= self.config.gradient_budget-self.gradient_steps:
                raise ValueError("Train steps exceed remaining gradient budget")
            lr = finite_number(action.get("lr", 0.03), 1e-5, 1., "lr")
            decay = finite_number(action.get("weight_decay", 0), 0., 0.1, "weight_decay")
            optimizer, scope = action.get("optimizer", "sgd"), action.get("scope", "all")
            if optimizer == "rule" and self.rules:
                from .optimizer_rules import validate_rule
                validate_rule(action.get("rule"))
            elif optimizer not in ("sgd","adam") or "rule" in action:
                raise ValueError("Unknown or disabled optimizer rule")
            if scope not in ("all", "head"):
                raise ValueError("Unknown optimizer or parameter scope")
            indices = action.get("indices", list(range(len(self.support.x))))
            self._indices(indices, len(self.support.x))
            if steps*len(indices)>self.config.example_budget-self.gradient_examples:
                raise ValueError("Training examples exceed remaining compute budget")
            # Reserve compute before attempting a potentially divergent update.
            self.gradient_steps += steps
            self.gradient_examples += steps*len(indices)
            self.total_cost += steps*self.config.gradient_cost
            self.learner.train(self.task, self.support.x[indices], self.support.y[indices],
                               steps, lr, optimizer, scope, decay, action.get("rule"))
        elif op == "label":
            if set(action) != {"op", "ids"}:
                raise ValueError("label requires exactly op and ids")
            ids = action["ids"]
            self._indices(ids, len(self.task.pool.x))
            if len(ids)>self.config.label_budget-self.labels_used or any(i in self.revealed for i in ids):
                raise ValueError("Labels exceed remaining budget or were already revealed")
            self.support = Dataset(torch.cat((self.support.x, self.task.pool.x[ids])),
                                   torch.cat((self.support.y, self.task.pool.y[ids])))
            self.revealed.update(ids)
            self.labels_used += len(ids)
            self.total_cost += len(ids)*self.config.label_cost
        elif op == "edit":
            if set(action) != {"op", "updates"} or not isinstance(action["updates"], list):
                raise ValueError("edit requires an updates list")
            delta = torch.zeros_like(self.learner.weights)
            seen = set()
            for patch in action["updates"]:
                if not isinstance(patch, dict) or set(patch) != {"index", "delta"}:
                    raise ValueError("Each patch requires index and delta")
                i = patch["index"]
                if type(i) is not int or not 0 <= i < len(delta) or i in seen:
                    raise ValueError("Invalid or duplicate weight index")
                delta[i] = finite_number(patch["delta"], -self.config.edit_scale, self.config.edit_scale, "delta")
                seen.add(i)
            self.learner.weights = (self.learner.weights+delta).clamp(-self.config.weight_limit, self.config.weight_limit)
        else:
            if set(action) != {"op"}:
                raise ValueError("stop/reset take no arguments")
            if op == "reset":
                self.learner.reset()
            else:
                self.done = True

    @staticmethod
    def _indices(indices, size):
        if (not isinstance(indices, list) or not indices or any(type(i) is not int or not 0<=i<size for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("Expected nonempty unique in-range integer indices")

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode ended")
        previous_score, previous_cost = self.feedback["score"], self.total_cost
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        valid, error = True, None
        try:
            self._apply(action)
        except (ValueError, TypeError, KeyError, OverflowError, FloatingPointError) as exc:
            valid, error = False, str(exc)[:200]
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
        self.feedback = self._feedback()
        self.done = self.done or self.actions_used >= self.config.action_budget
        event = {"valid": valid, "error": error, "feedback": dict(self.feedback), "budgets": self.budgets(),
                 "reward": self.feedback["score"]-previous_score-(self.total_cost-previous_cost), "done": self.done}
        self.events.append(copy.deepcopy(event))
        self.history.append({"action": copy.deepcopy(action) if valid else {"op": "invalid"},
                             "feedback": dict(self.feedback), "total_cost": self.total_cost})
        return event

    @torch.no_grad()
    def finish(self):
        self.done = True
        if self._result is None:
            initial = self.task.metrics(self.learner.forward(self.task.query.x, self.learner.initial_weights), self.task.query.y)
            final = self.task.metrics(self.learner.forward(self.task.query.x), self.task.query.y)
            self._result = {"initial_query": initial, "final_query": final,
                "query_gain": final["score"]-initial["score"],
                "meta_return": final["score"]-initial["score"]-self.total_cost,
                "cost": self.total_cost, "actions_used": self.actions_used, "gradient_steps": self.gradient_steps,
                "gradient_examples": self.gradient_examples,
                "labels_used": self.labels_used, "invalid_actions": self.invalid_actions,
                "feedback_evaluations": self.actions_used+1, "query_evaluations": 2}
        return copy.deepcopy(self._result)


def observation_messages(snapshot, planning=True):
    from ..language import rounded
    system = SYSTEM if planning else ("Adapt the small model using support examples and budgeted actions. "
        "Return exactly one action JSON object, such as {\"op\":\"train\",\"steps\":4,\"lr\":0.03,\"optimizer\":\"adam\"}. "
        "Use feedback to choose the next action. Query examples are hidden. No executable code.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(rounded(snapshot), separators=(",", ":"))}]


def messages(session):
    return observation_messages(session.snapshot())


def execute_plan(session, reply, finalize=True):
    if not isinstance(reply, dict) or set(reply) != {"plan"} or not isinstance(reply["plan"], list):
        raise ValueError("Expected {'plan': [action, ...]}")
    if len(reply["plan"]) > session.config.action_budget-session.actions_used:
        raise ValueError("Plan exceeds remaining action budget")
    for action in reply["plan"]:
        if session.done:
            break
        session.step(action)
    return session.finish() if finalize else session
