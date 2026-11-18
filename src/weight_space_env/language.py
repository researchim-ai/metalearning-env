"""Text prompts and vectorized outcome rewards shared by LLM and VLM training."""
from collections import OrderedDict
from dataclasses import replace
import json

import torch

from .env import EnvConfig, WeightSpaceBatch
from .session import EditingSession

SYSTEM = ("You are a neural weight programmer. Improve the small policy for the described task "
          "by editing its weights directly. Do not write training code. Return exactly one JSON object "
          "with schema {\"updates\":[{\"index\":0,\"delta\":-0.1}]}. "
          "Use unique indices and respect max_abs_delta. An empty list is a no-op. "
          "Your reward is the measured improvement after this edit, minus its cost.")


def make_session(config, seed, prefix_steps=0):
    if not 0 <= prefix_steps < config.edit_budget:
        raise ValueError("prefix_steps must leave at least one edit")
    session = EditingSession(replace(config, seed=int(seed)))
    rng = torch.Generator().manual_seed(int(seed) + 7000001)
    for _ in range(prefix_steps):
        session.env.step(torch.randn(session.env.weights.shape, generator=rng).tanh())
    return session


def rounded(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


def messages(session, visual=False):
    snapshot = session.snapshot()
    if visual:
        snapshot["image_legend"] = ("2x2 contact sheet, read left-to-right then top-to-bottom. "
            "Green cross is the goal (plots centered on the goal). Colored dots track four fixed rollouts across frames; "
            "plot extent is [-2,2] on each axis and out-of-range points are clipped. "
            "For bandit, colored squares are target actions and dots are policy actions; panels repeat.")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(rounded(snapshot), separators=(",", ":"))}]


def parse_completion(completion):
    """TRL conversational completions or plain text; strict final JSON contract."""
    if isinstance(completion, list):
        if len(completion) != 1 or completion[0].get("role") != "assistant":
            raise ValueError("Expected one assistant message")
        completion = completion[0]["content"]
    if not isinstance(completion, str) or len(completion) > 100000:
        raise ValueError("Expected a bounded text completion")
    text = completion.strip()
    if text.startswith("<think>"):
        _, separator, text = text.partition("</think>")
        if not separator:
            raise ValueError("Unfinished reasoning block")
        text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_pairs)


class WeightEditReward:
    """One real edit per completion; alternatives share the exact same task state.

    Group sampling/advantages/clipping/KL are owned by TRL, not reimplemented here.
    No candidate is committed to the state used to evaluate its siblings.
    """
    __name__ = "weight_edit_outcome"

    def __init__(self, config: EnvConfig, cache_size=64):
        self.config = replace(config, device="cpu")
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.last_metrics = {}

    def session(self, seed, prefix):
        key = (int(seed), int(prefix))
        if key not in self.cache:
            self.cache[key] = make_session(self.config, *key)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    @torch.no_grad()
    def __call__(self, completions, task_seed, prefix_steps, **kwargs):
        if not (len(completions) == len(task_seed) == len(prefix_steps)) or not completions:
            raise ValueError("Reward metadata must align with completions")
        sessions = [self.session(s, p) for s, p in zip(task_seed, prefix_steps)]
        actions, valid = [], []
        for completion, session in zip(completions, sessions):
            try:
                action = session.action_from_reply(parse_completion(completion))
                valid.append(True)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                action = torch.zeros_like(session.env.weights)
                valid.append(False)
            actions.append(action)
        batch = WeightSpaceBatch(replace(self.config, num_envs=len(sessions)))
        for name in ("weights", "spec", "task_ids", "probes", "scores", "initial_scores"):
            setattr(batch, name, torch.cat([getattr(s.env, name) for s in sessions]))
        if sessions[0].env.context is not None:
            batch.context = torch.cat([s.env.context for s in sessions])
        batch.steps = 0
        prior_scores = batch.scores.clone()
        _, reward, _, _ = batch.step(torch.cat(actions))
        mask = torch.tensor(valid)
        # Valid no-op = 0. Invalid = below any possible valid score delta.
        result = torch.where(mask, 10*reward, -11.0)
        self.last_metrics = {"valid_fraction": mask.float().mean().item(),
                             "mean_score_delta": (batch.scores-prior_scores)[mask].mean().item() if mask.any() else 0.0}
        return result.tolist()


def dataset_rows(config, count, seed_start=0, visual=False, prefix_steps_max=None):
    max_prefix = config.edit_budget-1 if prefix_steps_max is None else prefix_steps_max
    if type(max_prefix) is not int or not 0 <= max_prefix < config.edit_budget:
        raise ValueError("prefix_steps_max must be an integer in [0, edit_budget)")
    for seed in range(seed_start, seed_start + count):
        prefix = seed % (max_prefix+1)
        session = make_session(config, seed, prefix)
        row = {"prompt": messages(session, visual), "task_seed": seed, "prefix_steps": prefix}
        if visual:
            from .render import render_observation
            row["images"] = [render_observation(session)]
        yield row
