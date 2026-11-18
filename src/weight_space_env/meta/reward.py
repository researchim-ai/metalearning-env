from collections import OrderedDict

from ..language import parse_completion
from .backends import create_episode
from .session import execute_plan, messages


class MetaPlanReward:
    """GRPO outcome reward on a whole adaptation plan, including delayed benefits.

    Query data on training tasks supplies the outer objective. No query result
    is inserted into the observations used to generate the plan.
    """
    __name__ = "meta_plan_outcome"

    def __init__(self, config, cache_size=64):
        self.config, self.cache_size = config, cache_size
        self.cache, self.last_metrics = OrderedDict(), {}

    def episode(self, seed):
        if seed not in self.cache:
            self.cache[seed] = create_episode(self.config, int(seed))
            if len(self.cache)>self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(seed)
        return self.cache[seed]

    def __call__(self, completions, task_seed, **kwargs):
        if not completions or len(completions) != len(task_seed):
            raise ValueError("Completions and task seeds must align")
        results, valid = [], []
        c = self.config
        worst_cost = c.action_budget*(c.action_cost+c.invalid_cost) + c.gradient_budget*c.gradient_cost + c.label_budget*c.label_cost
        failure = -10*(2+worst_cost)
        for completion, seed in zip(completions, task_seed):
            episode = self.episode(int(seed)).clone()
            try:
                result = execute_plan(episode, parse_completion(completion))
                results.append(10*result["meta_return"])
                valid.append(result["invalid_actions"] == 0)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                results.append(failure)
                valid.append(False)
        self.last_metrics = {"valid_plan_fraction": sum(valid)/len(valid), "mean_meta_reward": sum(results)/len(results)}
        return results


def episode_images(episode):
    if not callable(getattr(episode, "images", None)):
        raise ValueError("Visual observations require a backend implementing images()")
    return episode.images()


def dataset_rows(config, count, seed_start=0, visual=False):
    for seed in range(seed_start, seed_start+count):
        episode = create_episode(config, seed)
        row = {"prompt": messages(episode), "task_seed": seed}
        if visual:
            row["images"] = episode_images(episode)
        yield row
