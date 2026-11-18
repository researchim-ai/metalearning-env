from dataclasses import asdict, dataclass
import math

import torch

from .policy import PolicyLayout
from .tasks import TASKS, score_policies
from .scenarios import (CONTEXT_DIM, CORRUPTIONS, OOD_CORRUPTIONS, SPLITS, TRAIN_CORRUPTIONS,
                        damage_policy, linear_controller, sample_context, split_seed)


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int = 128
    edit_budget: int = 8
    rollouts: int = 16
    inner_horizon: int = 24
    hidden: int = 0
    edit_scale: float = 0.25
    weight_limit: float = 4.0
    init_std: float = 0.15
    edit_penalty: float = 0.001
    tasks: tuple[str, ...] = TASKS
    device: str = "cpu"
    seed: int = 0
    suite: str = "legacy"
    split: str = "train"
    initialization: str = "random"
    corruption: str = "mixed"
    permute_hidden: bool = False
    sign_symmetry: bool = False
    dense_features: bool = False

    def __post_init__(self):
        for key in ("num_envs", "edit_budget", "rollouts", "inner_horizon"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not self.tasks or any(t not in TASKS for t in self.tasks):
            raise ValueError(f"tasks must be a nonempty subset of {TASKS}")
        if self.edit_scale <= 0 or self.weight_limit <= 0:
            raise ValueError("edit_scale and weight_limit must be positive")
        if self.init_std < 0 or self.edit_penalty < 0:
            raise ValueError("init_std and edit_penalty must be nonnegative")
        if not all(math.isfinite(getattr(self, k)) for k in
                   ("edit_scale", "weight_limit", "init_std", "edit_penalty")):
            raise ValueError("Numeric configuration must be finite")
        if self.suite not in ("legacy", "generalization") or self.split not in SPLITS:
            raise ValueError("Unknown suite or split")
        if self.initialization not in ("random", "repair", "mixed"):
            raise ValueError("Unknown initialization")
        if self.corruption not in ("mixed", *CORRUPTIONS):
            raise ValueError("Unknown corruption")
        if self.initialization != "random" and self.hidden != 0 and self.hidden < 4:
            raise ValueError("Controller-seeded policies need hidden=0 or hidden>=4")
        if (self.permute_hidden or self.sign_symmetry) and self.hidden == 0:
            raise ValueError("Hidden-unit symmetries require a hidden layer")
        if self.dense_features and self.hidden < 4:
            raise ValueError("Dense feature initialization requires hidden>=4")
        if self.suite == "legacy" and (self.initialization != "random" or self.permute_hidden or self.sign_symmetry or self.dense_features):
            raise ValueError("Repair initialization and symmetries require the generalization suite")


class WeightSpaceBatch:
    """Synchronous tensor API. Reset all rows after exactly edit_budget steps.

    An episode's finite query budget is part of the task, hence exhaustion is
    terminal (no value bootstrap). Reset costs one evaluation; every edit costs
    one more. No hidden candidate searches or inner gradient updates.
    """

    def __init__(self, config: EnvConfig = EnvConfig()):
        self.config = config
        self.device = torch.device(config.device)
        self.layout = PolicyLayout(config.hidden)
        self.action_dim = self.layout.size
        self.observation_dim = self.action_dim + 35 + (CONTEXT_DIM if config.suite == "generalization" else 0)
        seed = split_seed(config.seed, config.split) if config.suite == "generalization" else config.seed
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.context = None
        basis = torch.cat((torch.zeros(1, 4), torch.eye(4), -torch.eye(4)))
        self.behavior_probes = basis.to(self.device)[None].expand(config.num_envs, -1, -1)
        self.steps = config.edit_budget  # reset is mandatory

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.generator, device=self.device)

    @torch.no_grad()
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.generator.manual_seed(split_seed(seed, self.config.split)
                                       if self.config.suite == "generalization" else seed)
        c, n = self.config, self.config.num_envs
        allowed = torch.tensor([TASKS.index(t) for t in c.tasks], device=self.device)
        self.task_ids = allowed[torch.randint(len(allowed), (n,), generator=self.generator,
                                              device=self.device)]
        self.spec = torch.zeros(n, 14, device=self.device)
        self.spec.scatter_(1, self.task_ids[:, None], 1)
        self.spec[:, 3:11] = (self._rand(n, 8)*2-1) * (self.task_ids == 0)[:, None]
        self.spec[:, 11] = 1 + 2*self._rand(n)
        self.spec[:, 12] = 0.8 + 0.19*self._rand(n)
        self.spec[:, 13] = (0.5 + self._rand(n)) * (self.task_ids == 2)
        self.context = sample_context(self) if c.suite == "generalization" else None
        self.weights = (torch.randn(n, self.action_dim, generator=self.generator,
                                    device=self.device) * c.init_std).clamp(-c.weight_limit, c.weight_limit)
        self.corruption_names = ["scratch"]*n
        if c.initialization != "random":
            basis = None
            if c.dense_features:
                features = torch.randn(n, c.hidden, 4, generator=self.generator, device=self.device)
                basis = torch.linalg.qr(features, mode="reduced").Q
            clean = self.layout.embed_linear(linear_controller(self.spec, self.context), basis=basis).clamp(-c.weight_limit, c.weight_limit)
            pool = OOD_CORRUPTIONS if c.split == "test_ood" else TRAIN_CORRUPTIONS
            if c.corruption != "mixed":
                pool = (c.corruption,)
            kind_ids = torch.randint(len(pool), (n,), generator=self.generator, device=self.device).tolist()
            self.corruption_names = [pool[i] for i in kind_ids]
            damaged = damage_policy(self.layout, clean, self.corruption_names, self.generator)
            repair = self._rand(n) < (0.5 if c.initialization == "mixed" else 1.0)
            self.weights = torch.where(repair[:, None], damaged, self.weights).clamp(-c.weight_limit, c.weight_limit)
            self.corruption_names = [kind if yes else "scratch" for kind, yes in zip(self.corruption_names, repair.tolist())]
        self.probes = self._rand(n, c.rollouts, 4)*2-1
        if c.permute_hidden or c.sign_symmetry:
            h = self.layout.hidden
            permutation = self._rand(n, h).argsort(1) if c.permute_hidden else torch.arange(h, device=self.device).expand(n, -1)
            signs = torch.where(self._rand(n, h) < 0.5, -1., 1.) if c.sign_symmetry else None
            self.weights = self.layout.permute(self.weights, permutation, signs)
        self.steps = 0
        self.last_reward = torch.zeros(n, device=self.device)
        self.scores = self._score(self.weights)
        self.initial_scores = self.scores.clone()
        return self.observe(), self.info()

    def _score(self, weights, probes=None):
        return score_policies(self.layout, weights, self.task_ids, self.spec,
                              self.probes if probes is None else probes, self.config.inner_horizon, self.context)

    @torch.no_grad()
    def observe(self):
        behavior = self.layout.forward(self.weights, self.behavior_probes).flatten(1)
        remaining = self.weights.new_full((self.config.num_envs, 1),
                                         1 - self.steps/self.config.edit_budget)
        public_spec = self.spec if self.context is None else torch.cat((self.spec, self.context), 1)
        return torch.cat((self.weights / self.config.weight_limit, public_spec, behavior,
                          self.scores[:, None], remaining, self.last_reward[:, None]), 1)

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        if self.steps >= self.config.edit_budget:
            raise RuntimeError("Episode ended or not started: call reset()")
        action = torch.as_tensor(action, device=self.device, dtype=torch.float32)
        if action.shape != self.weights.shape or not bool(torch.isfinite(action).all()):
            raise ValueError(f"Expected finite action of shape {tuple(self.weights.shape)}")
        delta = action.clamp(-1, 1) * self.config.edit_scale
        new_weights = (self.weights + delta).clamp(-self.config.weight_limit, self.config.weight_limit)
        new_scores = self._score(new_weights)
        penalty = self.config.edit_penalty * (new_weights-self.weights).square().mean(1)
        reward = new_scores - self.scores - penalty
        self.weights, self.scores, self.last_reward = new_weights, new_scores, reward
        self.steps += 1
        done = torch.full((self.config.num_envs,), self.steps == self.config.edit_budget,
                          dtype=torch.bool, device=self.device)
        return self.observe(), reward.clone(), done, self.info()

    def info(self):
        return {"score": self.scores.clone(), "initial_score": self.initial_scores.clone(),
                "task_id": self.task_ids.clone(), "evaluations": self.steps + 1,
                "inner_transitions": (self.steps + 1)*self.config.rollouts *
                    torch.where(self.task_ids == 0, 1, self.config.inner_horizon)}

    def config_dict(self):
        return asdict(self.config)
