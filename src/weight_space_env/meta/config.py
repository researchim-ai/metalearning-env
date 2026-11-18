from dataclasses import dataclass, field
import math

from ..scenarios import SPLITS


@dataclass(frozen=True)
class MetaConfig:
    backend: str = "supervised"
    families: tuple[str, ...] = ("affine", "sinusoid", "classification", "dynamics")
    split: str = "train"
    seed: int = 0
    input_dim: int = 4
    output_dim: int = 2
    hidden: int = 8
    support_size: int = 8
    pool_size: int = 16
    feedback_size: int = 24
    query_size: int = 128
    action_budget: int = 6
    gradient_budget: int = 24
    example_budget: int = 1024
    label_budget: int = 8
    edit_scale: float = 0.25
    weight_limit: float = 6.0
    gradient_cost: float = 0.001
    label_cost: float = 0.002
    action_cost: float = 0.001
    invalid_cost: float = 0.02
    allowed_ops: tuple[str, ...] = ("edit", "train", "label", "reset", "stop")
    policy_env: dict = field(default_factory=dict)
    backend_options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.split not in SPLITS:
            raise ValueError("Unknown meta split")
        for name in ("input_dim", "output_dim", "support_size", "feedback_size", "query_size", "action_budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("hidden", "pool_size", "gradient_budget", "example_budget", "label_budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("edit_scale", "weight_limit", "gradient_cost", "label_cost", "action_cost", "invalid_cost"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not self.edit_scale or not self.weight_limit or not self.families:
            raise ValueError("Require positive edit bounds and nonempty families")
        if (not self.allowed_ops or any(not isinstance(op, str) or not op for op in self.allowed_ops)
                or len(set(self.allowed_ops)) != len(self.allowed_ops)):
            raise ValueError("Action capability names must be unique nonempty strings")


def meta_config(config):
    return MetaConfig(**config.get("meta_env", {}))
