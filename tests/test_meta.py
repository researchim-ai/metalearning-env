from dataclasses import replace
import json

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import pytest
import torch

from weight_space_env.meta import MetaConfig, MetaLearningEnv, create_episode, execute_plan
from weight_space_env.meta.evaluation import baseline_policy, compare, run
from weight_space_env.meta.reward import MetaPlanReward, episode_images
from weight_space_env.meta.teachers import optimizer_plan, teacher_plan


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def cfg(**kwargs):
    return MetaConfig(**{**dict(families=("affine",), query_size=32), **kwargs})


@pytest.mark.parametrize("family", ["affine", "sinusoid", "classification", "dynamics"])
def test_task_reproducibility_and_query_is_not_in_observation(family):
    config = cfg(families=(family,))
    a, b = create_episode(config, 3), create_episode(config, 3)
    assert a.snapshot() == b.snapshot() and a.fingerprint == b.fingerprint
    observation = a.snapshot()
    assert "query" not in observation and "labels" not in observation["unlabeled_pool"]
    assert "inputs" not in observation["feedback"]
    assert not torch.equal(a.task.query.x[:8], a.support.x)
    c = create_episode(replace(config, split="test_id"), 3)
    assert a.fingerprint != c.fingerprint
    # Public data and initial model are invariant to private-query sample count.
    d = create_episode(replace(config, query_size=64), 3)
    assert a.snapshot() == d.snapshot()


def test_inner_training_cannot_use_query_labels_and_finishing_is_terminal():
    a, b = create_episode(cfg(), 7), create_episode(cfg(), 7)
    b.task.query.y += 100
    plan = optimizer_plan(a.config)
    execute_plan(a, plan, finalize=False)
    execute_plan(b, plan, finalize=False)
    torch.testing.assert_close(a.learner.weights, b.learner.weights)
    assert a.feedback == b.feedback
    assert a.finish()["final_query"]["score"] != b.finish()["final_query"]["score"]
    assert "final_query" not in a.snapshot()
    with pytest.raises(RuntimeError):
        a.step({"op": "reset"})
    assert a.finish() == a.finish()  # terminal query evaluation is cached


def test_label_requests_append_in_order_and_are_not_free_or_repeatable():
    e = create_episode(cfg(label_budget=2))
    initial = len(e.support.x)
    result = e.step({"op": "label", "ids": [3, 1]})
    assert result["valid"] and e.labels_used == 2
    torch.testing.assert_close(e.support.y[initial:], e.task.pool.y[[3, 1]])
    assert 3 not in e.snapshot()["unlabeled_pool"]["ids"]
    before = e.support.x.clone()
    assert not e.step({"op": "label", "ids": [1]})["valid"]
    assert not e.step({"op": "label", "ids": [2]})["valid"]
    assert e.labels_used == 2 and torch.equal(e.support.x, before)
    assert e.total_cost > 2*e.config.label_cost


def test_gradient_budget_optimizer_state_scope_and_reset():
    e = create_episode(cfg(gradient_budget=4, action_budget=8))
    e.step({"op": "train", "steps": 2, "lr": 0.03, "optimizer": "adam"})
    assert e.learner.adam_steps == 2 and e.learner.m.abs().sum()>0
    before = e.learner.weights.clone()
    e.step({"op": "train", "steps": 2, "lr": 0.03, "optimizer": "adam", "scope": "head"})
    head = e.learner.layout[-2]["start"]
    torch.testing.assert_close(before[:head], e.learner.weights[:head])
    before = e.learner.weights.clone()
    assert not e.step({"op": "train", "steps": 1})["valid"]
    torch.testing.assert_close(before, e.learner.weights)
    cost = e.total_cost
    e.step({"op": "reset"})
    torch.testing.assert_close(e.learner.weights, e.learner.initial_weights)
    assert e.gradient_steps == 4 and e.total_cost>cost
    assert e.learner.adam_steps == 0 and not e.learner.m.any()
    assert e.learner.weights.grad_fn is None and not e.learner.weights.requires_grad


def test_training_example_budget_prevents_large_batch_compute_loophole():
    e = create_episode(cfg(example_budget=8, gradient_budget=20))
    assert not e.step({"op": "train", "steps": 2})["valid"]
    assert e.gradient_examples == 0 and e.gradient_steps == 0
    assert e.step({"op": "train", "steps": 2, "indices": [0, 1, 2, 3]})["valid"]
    assert e.gradient_examples == 8 and e.budgets()["training_examples_remaining"] == 0
    assert not e.step({"op": "train", "steps": 1, "indices": [0]})["valid"]


def test_invalid_edits_are_atomic_and_consume_actions():
    e = create_episode(cfg())
    before = e.learner.weights.clone()
    for action in [
        {"op": "edit", "updates": [{"index": 0, "delta": float("nan")}]},
        {"op": "edit", "updates": [{"index": 0, "delta": 0.1}]*2},
        {"op": "train", "steps": True}, {"op": "train", "lr": 100},
        {"op": "train", "indices": [999]}, {"op": "train", "code": "arbitrary code"}]:
        assert not e.step(action)["valid"]
        torch.testing.assert_close(before, e.learner.weights)
    assert e.done and e.invalid_actions == e.config.action_budget


def test_public_snapshots_and_siblings_do_not_alias_state():
    e = create_episode(cfg())
    snapshot = e.snapshot()
    snapshot["model"]["tensors"][0]["shape"][0] = 999
    snapshot["support"]["labels"][0][0] = 100
    assert e.learner.layout[0]["shape"][0] == e.config.hidden
    assert e.support.y[0, 0] != 100
    sibling = e.clone()
    sibling.step({"op": "train", "steps": 4})
    assert not torch.equal(e.learner.weights, sibling.learner.weights)
    assert e.gradient_steps == 0 and e.actions_used == 0


def test_plan_reward_is_an_outer_query_objective_and_delayed_training_works():
    config = cfg()
    reward = MetaPlanReward(config)
    plan = optimizer_plan(config)
    texts = [json.dumps(plan), '{"plan":[]}', json.dumps(plan), 'invalid JSON']
    with torch.no_grad():  # inner gradients must still work inside a no_grad rollout
        values = reward(texts, [7]*4)
    assert values[0] > values[1] == 0
    assert values[0] == pytest.approx(values[2])
    assert values[3]<-10 and reward.episode(7).gradient_steps == 0
    e = create_episode(config, 7)
    expected = execute_plan(e, plan)["meta_return"]*10
    assert values[0] == pytest.approx(expected)
    label_only = {"plan": [{"op": "label", "ids": [0, 1]}]}
    assert execute_plan(create_episode(config, 7), label_only)["meta_return"] < 0


def test_teacher_uses_feedback_without_touching_query_or_mutating_episode():
    e = create_episode(cfg(), 7)
    e.task.query.x.fill_(float("nan"))
    e.task.query.y.fill_(float("nan"))
    before = e.snapshot()
    plan = teacher_plan(e)
    assert e.snapshot() == before and e._result is None
    branch = execute_plan(e.clone(), plan, finalize=False)
    assert branch.feedback["score"]-branch.total_cost >= e.feedback["score"]-1e-6


def test_gym_reward_equals_query_gain_minus_all_costs():
    env = MetaLearningEnv(cfg(action_budget=2, gradient_budget=8))
    obs, _ = env.reset(seed=7)
    total = 0
    for index in range(2):
        obs, reward, terminated, truncated, info = env.step(json.dumps({"op": "train", "steps": 4, "optimizer": "adam"}))
        total += reward
        assert not truncated
        assert ("meta_result" in info) == terminated
    assert total == pytest.approx(info["meta_result"]["meta_return"])
    check_env(MetaLearningEnv(cfg()), skip_render_check=True)
    registered = gym.make("MetaLearning-v0", families=("affine",))
    assert registered.reset(seed=3)[0]


def test_repair_backend_uses_same_episode_interface_and_hidden_query():
    config = cfg(backend="policy_repair", action_budget=3)
    e = create_episode(config, 2)
    assert e.snapshot()["kind"] == "control"
    assert e.snapshot()["actions"]["allowed"] == ["edit", "stop"]
    assert not e.step({"op": "train", "steps": 1})["valid"]
    assert e.step({"op": "edit", "updates": []})["valid"]
    assert e.finish()["query_gain"] == 0
    assert e.gradient_steps == 0
    pytest.importorskip("PIL")
    assert episode_images(e)[0].mode == "RGB"
    with pytest.raises(ValueError):
        episode_images(create_episode(cfg()))


def test_custom_task_registration_and_arbitrary_mlp_dimensions():
    from weight_space_env.meta import Dataset, MetaTask, register_task
    from weight_space_env.meta.tasks import FAMILIES

    def factory(config, seed):
        def data(n):
            x = torch.linspace(-1, 1, n)[:, None]
            return Dataset(x, x.square())
        return MetaTask("quadratic_test", "regression", "Infer a quadratic", data(8), data(16), data(24), data(32))

    register_task("quadratic_test", factory)
    try:
        with pytest.raises(ValueError):
            register_task("quadratic_test", factory)
        e = create_episode(cfg(families=("quadratic_test",), input_dim=1, output_dim=1, hidden=3))
        assert e.learner.forward(e.support.x).shape == (8, 1)
        assert e.step({"op": "train", "steps": 2})["valid"]
    finally:
        del FAMILIES["quadratic_test"]


def test_matched_benchmark_improves_affine_and_rejects_incomparable_runs():
    config = cfg()
    a = run(config, lambda c: baseline_policy("noop", c), episodes=8)
    b = run(config, lambda c: baseline_policy("adam", c), episodes=8)
    result = compare(a["records"], b["records"])
    assert result["query_gain"]["mean_paired_difference"] > 0.05
    wrong = [dict(r) for r in b["records"]]
    wrong[0]["scenario_digest"] = "different task"
    with pytest.raises(ValueError):
        compare(a["records"], wrong)


def test_meta_training_refuses_test_split_before_loading_model():
    from weight_space_env.meta.training import train_meta
    with pytest.raises(ValueError, match="split='train'"):
        train_meta({"meta_env": {"split": "test_ood"}})
