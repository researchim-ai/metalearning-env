import json
import string

import gymnasium as gym
from gymnasium import spaces

from ..language import parse_completion
from .backends import create_episode
from .config import MetaConfig


class MetaLearningEnv(gym.Env):
    """Text-action Gym API; episode reward sums to query_gain minus costs.

    Dense feedback-score shaping is cancelled at termination. The only query
    information returned by this API appears once adaptation has ended.
    """
    metadata = {"render_modes": []}

    def __init__(self, config=None, **kwargs):
        self.config = config or MetaConfig(**kwargs)
        self.action_space = spaces.Text(max_length=100000, min_length=1, charset=string.printable)
        self.observation_space = spaces.Text(max_length=1000000, min_length=1, charset=string.printable)
        self.episode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task_seed = seed if seed is not None else int(self.np_random.integers(0, 2**31))
        self.episode = create_episode(self.config, task_seed)
        self.initial_feedback_score = self.episode.snapshot()["feedback"]["score"]
        return json.dumps(self.episode.snapshot()), {"task_seed": task_seed}

    def step(self, action):
        if self.episode is None:
            raise RuntimeError("Call reset first")
        try:
            decoded = parse_completion(action)
        except (ValueError, TypeError, KeyError, RecursionError):
            decoded = {"op": "invalid_json"}
        event = self.episode.step(decoded)
        reward = event["reward"]
        info = {"valid": event["valid"], "error": event["error"]}
        if event["done"]:
            result = self.episode.finish()
            feedback_gain = event["feedback"]["score"]-self.initial_feedback_score
            reward += result["query_gain"]-feedback_gain
            info["meta_result"] = result
        return json.dumps(self.episode.snapshot()), reward, event["done"], False, info
