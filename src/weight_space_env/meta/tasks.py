"""Register episodic supervised tasks without exposing their generating parameters."""
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from ..scenarios import split_seed


def rng(seed, split, role):
    return torch.Generator().manual_seed(split_seed(seed, f"meta:{split}:{role}"))


@dataclass
class Dataset:
    x: torch.Tensor
    y: torch.Tensor


@dataclass
class MetaTask:
    family: str
    kind: str
    description: str
    support: Dataset
    pool: Dataset
    feedback: Dataset
    query: Dataset

    def loss(self, predictions, labels):
        if self.kind == "classification":
            return F.cross_entropy(predictions, labels.long())
        return (predictions-labels).square().mean()

    def metrics(self, predictions, labels):
        loss = self.loss(predictions, labels).item()
        result = {"loss": loss, "score": 1/(1+loss)}
        if self.kind == "classification":
            result["accuracy"] = (predictions.argmax(-1) == labels).float().mean().item()
        return result


FAMILIES: dict[str, Callable] = {}


def register_task(name, factory=None):
    """factory(config, seed) -> MetaTask; duplicate registrations are errors."""
    def install(fn):
        if name in FAMILIES:
            raise ValueError(f"Task family already registered: {name}")
        FAMILIES[name] = fn
        return fn
    return install(factory) if factory is not None else install


def sample_task(config, seed, family=None):
    if family is None:
        g = rng(seed, config.split, "family")
        family = config.families[torch.randint(len(config.families), (), generator=g).item()]
    if family not in FAMILIES:
        raise ValueError(f"Unknown task family {family}; registered: {tuple(FAMILIES)}")
    task = FAMILIES[family](config, seed)
    if task.kind not in ("regression", "classification"):
        raise ValueError("Custom tasks must define regression or classification loss semantics")
    for part in (task.support, task.pool, task.feedback, task.query):
        if part.x.ndim != 2 or part.x.shape[1] != config.input_dim or len(part.x) != len(part.y):
            raise ValueError("Invalid task data shape")
        if not torch.isfinite(part.x).all() or not torch.isfinite(part.y).all():
            raise ValueError("Task data must be finite")
        if task.kind == "regression" and part.y.shape != (len(part.x), config.output_dim):
            raise ValueError("Regression targets must match output_dim")
        if task.kind == "classification" and (part.y.dtype != torch.long or part.y.ndim != 1 or
                (len(part.y) and (part.y.min()<0 or part.y.max()>=config.output_dim))):
            raise ValueError("Class indices must be in [0, output_dim)")
    return task


def datasets(config, seed, label, scale=1.0):
    result = []
    for role, count in (("support", config.support_size), ("pool", config.pool_size),
                        ("feedback", config.feedback_size), ("query", config.query_size)):
        g = rng(seed, config.split, role)
        # Disjoint random streams: query_size never changes the support/pool.
        x = (torch.rand(count, config.input_dim, generator=g)*2-1)*scale
        if config.split == "test_ood" and role == "query":
            x *= 1.4
        result.append(Dataset(x, label(x)))
    return result


@register_task("affine")
def affine(config, seed):
    g = rng(seed, config.split, "parameters")
    scale = 1.5 if config.split == "test_ood" else 0.7
    weight = torch.randn(config.input_dim, config.output_dim, generator=g)*scale/config.input_dim**0.5
    bias = torch.randn(config.output_dim, generator=g)*0.3
    parts = datasets(config, seed, lambda x: x@weight+bias)
    return MetaTask("affine", "regression", "Infer an unknown affine vector function from the labeled examples.", *parts)


@register_task("sinusoid")
def sinusoid(config, seed):
    g = rng(seed, config.split, "parameters")
    amplitude = 0.3+torch.rand(config.output_dim, generator=g)
    frequency = (1.7 if config.split == "test_ood" else 0.5) + torch.rand(config.output_dim, generator=g)
    phase = torch.rand(config.output_dim, generator=g)*6.2831853
    parts = datasets(config, seed, lambda x: amplitude*torch.sin(x[:, :1]*frequency+phase), scale=3.0)
    return MetaTask("sinusoid", "regression", "Adapt to an unknown sinusoidal function of input coordinate zero; other coordinates are distractors.", *parts)


@register_task("classification")
def classification(config, seed):
    if config.output_dim < 2:
        raise ValueError("Classification requires output_dim>=2")
    g = rng(seed, config.split, "parameters")
    weight = torch.randn(config.input_dim, config.output_dim, generator=g)
    bias = torch.randn(config.output_dim, generator=g)*0.4
    nonlinear = torch.randn(config.input_dim, config.output_dim, generator=g)
    permutation = torch.randperm(config.output_dim, generator=g)

    def label(x):
        logits = x@weight+bias
        if config.split == "test_ood":
            logits += 0.7*torch.sin(2*x@nonlinear)
        return permutation[logits.argmax(-1)]

    parts = datasets(config, seed, label)
    return MetaTask("classification", "classification", "Learn episode-specific class labels from support examples; output logits, not class IDs. Label meanings vary between episodes.", *parts)


@register_task("dynamics")
def dynamics(config, seed):
    d = config.output_dim
    if config.input_dim != 2*d:
        raise ValueError("Dynamics requires input_dim=2*output_dim (state then control)")
    g = rng(seed, config.split, "parameters")
    a = 0.8*torch.eye(d)+0.15*torch.randn(d, d, generator=g)
    b = torch.randn(d, d, generator=g)*(0.9 if config.split == "test_ood" else 0.35)
    bias = torch.randn(d, generator=g)*0.1
    parts = datasets(config, seed, lambda x: x[:, :d]@a+x[:, d:]@b+bias)
    return MetaTask("dynamics", "regression", "Identify an unknown one-step controlled dynamics model: input is [state, control], output is next state.", *parts)
