"""Direct weight editing, with no gradients through the inner policies."""
from gymnasium.envs.registration import register

from .env import EnvConfig, WeightSpaceBatch
from .gym_env import WeightSpaceEnv

register(id="WeightSpace-v0", entry_point="weight_space_env:WeightSpaceEnv")
register(id="MetaLearning-v0", entry_point="weight_space_env.meta:MetaLearningEnv")

__all__ = ["EnvConfig", "WeightSpaceBatch", "WeightSpaceEnv"]
