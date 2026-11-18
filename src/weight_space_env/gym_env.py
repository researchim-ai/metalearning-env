from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from .env import EnvConfig, WeightSpaceBatch


class WeightSpaceEnv(gym.Env):
    """Single-row Gymnasium adapter; use WeightSpaceBatch for fast training."""
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, **kwargs):
        self.batch = WeightSpaceBatch(replace(config or EnvConfig(**kwargs), num_envs=1, device="cpu"))
        self.action_space = spaces.Box(-1, 1, (self.batch.action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.batch.observation_dim,), dtype=np.float32)

    def _info(self, info):
        return {k: v[0].item() if isinstance(v, torch.Tensor) else v for k, v in info.items()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.batch.reset(seed=seed)
        return obs[0].numpy().copy(), self._info(info)

    def step(self, action):
        obs, reward, done, info = self.batch.step(torch.as_tensor(np.asarray(action))[None])
        return obs[0].numpy().copy(), reward[0].item(), done[0].item(), False, self._info(info)
