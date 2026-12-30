"""A small contextual bandit student trained on sampled actions and binary rewards."""
import copy
from dataclasses import asdict
import hashlib
import json

import numpy as np

from ..scenarios import split_seed
from .session import finite_number

REVISION = "inner-rl-v1"
OPS = ("train", "reset", "stop")
DESCRIPTIONS = {"hidden_bandit": "Unknown reward rule, linear or quadratic. Use feedback to choose features",
                "linear_bandit": "Linear context-dependent arm rewards",
                "quadratic_bandit": "Rewards depend on squared context coordinates"}


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class InnerRLEpisode:
    def __init__(self, config, seed, family=None):
        self.config = config
        def generator(role):
            return np.random.default_rng(split_seed(seed, f"inner:{config.split}:{role}"))
        self.family = family or str(generator("family").choice(config.families))
        if self.family not in DESCRIPTIONS or self.family not in config.families:
            raise ValueError("Unknown inner RL family")
        if set(config.allowed_ops) != set(OPS) or not 2 <= config.output_dim <= 16:
            raise ValueError("Inner RL needs train/reset/stop and 2..16 arms")
        d, arms = config.input_dim, config.output_dim
        self._linear = (bool(generator("regime").integers(2)) if self.family == "hidden_bandit"
                        else self.family == "linear_bandit")
        self._rule = generator("rule").normal(size=(d, arms))
        self._feedback = self._contexts(generator("feedback"), config.feedback_size)
        self._query = self._contexts(generator("query"), config.query_size)
        self._rng = generator("interaction")
        self.weights = np.zeros((2*d, arms))
        self.actions_used = self.gradient_examples = self.gradient_steps = self.invalid_actions = 0
        self.total_cost = 0.
        self.done = False
        self.history, self.events, self.diagnostics = [], [], {}
        self.initial_feedback = self.feedback = self._score(self._feedback)
        self.fingerprint = hashlib.sha256(json.dumps(
            [REVISION, asdict(config), seed, self.family], sort_keys=True).encode()).hexdigest()

    def clone(self):
        return copy.deepcopy(self)

    def _contexts(self, generator, size):
        x = generator.normal(size=(size, self.config.input_dim))
        if self.config.split == "test_ood":
            x[:, ::2] *= 1.6
        return np.concatenate([x, (x*x-1)/np.sqrt(2)], axis=1)

    def _rewards(self, x):
        d = self.config.input_dim
        features = x[:, :d] if self._linear else x[:, d:]
        best = (features @ self._rule).argmax(axis=1)
        return .1 + .8 * (best[:,None] == np.arange(self.config.output_dim))

    def _score(self, x):
        score = float((softmax(x @ self.weights)*self._rewards(x)).sum(axis=1).mean())
        return {"score":score, "loss":1-score}

    def budgets(self):
        c = self.config
        return {"actions_remaining":c.action_budget-self.actions_used,
                "gradient_steps_remaining":c.gradient_budget-self.gradient_steps,
                "training_examples_remaining":c.example_budget-self.gradient_examples,
                "labels_remaining":0}

    def snapshot(self):
        return copy.deepcopy({"backend":"inner_rl", "task":self.family,
            "description":DESCRIPTIONS[self.family]+". Train a softmax student using REINFORCE. "
            "Each example is a fresh context and one sampled arm reward. Maximize expected reward.",
            "student":{"arms":self.config.output_dim,"context_dim":self.config.input_dim,
                       "weight_norm":float(np.linalg.norm(self.weights))},
            "diagnostics":self.diagnostics, "feedback":self.feedback, "budgets":self.budgets(),
            "actions_used":self.actions_used, "recent_history":self.history[-4:],
            "costs":{"total":self.total_cost,"per_action":self.config.action_cost,
                     "per_gradient_step":self.config.gradient_cost,"invalid":self.config.invalid_cost},
            "actions":{"allowed":list(OPS),"train":{"op":"train","steps":4,"batch_size":16,
                        "lr":1., "epsilon":.1,"features":"both"},
                       "limits":"steps 1..64, batch_size 1..256, lr 0.0001..10, epsilon 0..1. "
                       "features selects updated weights: linear, quadratic or both. "
                       "reset clears weights without refunding budgets or rewinding samples."}})

    def _train(self, action):
        if set(action)-{"op","steps","batch_size","lr","epsilon","features"}:
            raise ValueError("Unknown train fields")
        steps, batch = action.get("steps",1), action.get("batch_size",16)
        if (type(steps) is not int or type(batch) is not int or not 1<=steps<=64 or not 1<=batch<=256
                or steps > self.budgets()["gradient_steps_remaining"]
                or steps*batch > self.budgets()["training_examples_remaining"]):
            raise ValueError("Invalid or over-budget steps/batch_size")
        lr = finite_number(action.get("lr",1.),.0001,10.,"lr")
        eps = finite_number(action.get("epsilon",.1),0.,1.,"epsilon")
        mode = action.get("features","both")
        if mode not in ("linear","quadratic","both"):
            raise ValueError("Unknown feature group")
        self.gradient_examples += steps*batch
        self.gradient_steps += steps
        self.total_cost += steps*self.config.gradient_cost
        arms = self.config.output_dim
        counts = np.zeros(arms,dtype=int)
        rewards = 0
        idx = np.arange(batch)
        for _ in range(steps):
            x = self._contexts(self._rng,batch)
            p = softmax(x @ self.weights)
            behavior = (1-eps)*p + eps/arms
            chosen = (self._rng.random((batch,1)) > behavior.cumsum(axis=1)).sum(axis=1).clip(max=arms-1)
            reward = self._rng.random(batch) < self._rewards(x)[idx,chosen]
            counts += np.bincount(chosen,minlength=arms)
            rewards += int(reward.sum())
            # Importance correction estimates the target policy gradient under epsilon exploration.
            ratio = p[idx,chosen] / behavior[idx,chosen] if eps else np.ones(batch)
            direction = -p
            direction[idx,chosen] += 1
            grad = x.T @ (direction*((reward-.5)*ratio)[:,None])/batch
            if mode == "quadratic":
                grad[:self.config.input_dim] = 0
            elif mode == "linear":
                grad[self.config.input_dim:] = 0
            self.weights += lr*grad
        self.diagnostics = {"sample_reward":rewards/(steps*batch),"arm_counts":counts.tolist(),
            "last_gradient_norm":float(np.linalg.norm(grad)),
            "last_policy_entropy":float(-(p*np.log(p.clip(min=1e-30))).sum(axis=1).mean())}

    def step(self,action):
        if self.done:
            raise RuntimeError("Episode already finished")
        before, cost = self.feedback["score"], self.total_cost
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        error = None
        try:
            if not isinstance(action,dict) or action.get("op") not in OPS:
                raise ValueError("Invalid operation")
            if action["op"]=="train":
                self._train(action)
            elif len(action)!=1:
                raise ValueError("Unexpected action fields")
            elif action["op"]=="reset":
                self.weights.fill(0)
                self.diagnostics = {}
            else:
                self.done = True
        except (ValueError,OverflowError) as exc:
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
            error = str(exc)
        self.done |= self.actions_used >= self.config.action_budget
        self.feedback = self._score(self._feedback)
        event = {"valid":error is None,"error":error,"feedback":dict(self.feedback),"budgets":self.budgets(),
                 "reward":self.feedback["score"]-before-(self.total_cost-cost),"done":self.done}
        self.events.append(copy.deepcopy(event))
        self.history.append({"action":copy.deepcopy(action),"valid":error is None,"feedback":dict(self.feedback)})
        return event

    def finish(self):
        self.done = True
        score = 1/self.config.output_dim*.8+.1
        final = self._score(self._query)
        gain = final["score"]-score
        return {"initial_query":{"score":score,"loss":1-score},"final_query":final,
                "query_gain":gain,"meta_return":gain-self.total_cost,"cost":self.total_cost,
                "actions_used":self.actions_used,"gradient_steps":self.gradient_steps,
                "gradient_examples":self.gradient_examples,"labels_used":0,"invalid_actions":self.invalid_actions,
                "query_evaluations":1,"feedback_evaluations":1+self.actions_used}


def inner_policy(obs):
    budgets = obs["budgets"]
    steps = min(8,budgets["gradient_steps_remaining"],budgets["training_examples_remaining"]//16)
    action = {"op":"stop"}
    if steps:
        action = {"op":"train","steps":steps,"batch_size":16,"lr":2.,"epsilon":.1,
                  "features":{"linear_bandit":"linear","quadratic_bandit":"quadratic"}.get(
                      obs["task"].split("/")[-1],"both")}
    return {"action":action,"memory":""}
