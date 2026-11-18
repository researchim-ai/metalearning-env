from dataclasses import replace
import json

import pytest
import torch

from weight_space_env import EnvConfig, WeightSpaceBatch
from weight_space_env.grpo import teacher_reply
from weight_space_env.language import WeightEditReward, make_session
from weight_space_env.policy import PolicyLayout
from weight_space_env.protocol import evaluate_case, paired_difference, prepare_case
from weight_space_env.scenarios import (OOD_CORRUPTIONS, TRAIN_CORRUPTIONS, controller_target,
                                        linear_controller, split_seed)
from weight_space_env.session import EditingSession
from weight_space_env.suite import reference_editor, run_suite
from weight_space_env.tasks import control_step


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def config(**kwargs):
    return EnvConfig(**{**dict(suite="generalization", hidden=8, initialization="repair",
                               tasks=("reach", "stabilize"), rollouts=8, inner_horizon=12), **kwargs})


def test_splits_are_disjoint_reproducible_and_have_structural_holdouts():
    assert len({split_seed(3, s) for s in ("train", "validation", "test_id", "test_ood")}) == 4
    train = WeightSpaceBatch(config(num_envs=128))
    ood = WeightSpaceBatch(config(num_envs=128, split="test_ood"))
    before, _ = train.reset()
    after, _ = train.reset(seed=train.config.seed)
    torch.testing.assert_close(before, after)
    ood.reset()
    assert set(train.corruption_names) <= set(TRAIN_CORRUPTIONS)
    assert set(ood.corruption_names) <= set(OOD_CORRUPTIONS)
    assert set(train.corruption_names).isdisjoint(ood.corruption_names)
    angle_train = torch.atan2(train.context[:, 2], train.context[:, 0]).abs()
    angle_ood = torch.atan2(ood.context[:, 2], ood.context[:, 0]).abs()
    assert angle_train.max() <= 0.650001 and angle_ood.min() >= 1.199999
    assert train.context[:, 4:6].abs().max() <= 0.5
    assert ood.context[:, 4:6].abs().min() >= 0.7
    assert torch.linalg.det(train.context[:, :4].view(-1, 2, 2)).abs().min() > 0.5


def test_hidden_symmetries_preserve_arbitrary_networks_and_weight_edits():
    layout = PolicyLayout(8)
    rng = torch.Generator().manual_seed(19)
    w = torch.randn(9, layout.size, generator=rng)
    p = torch.rand(9, 8, generator=rng).argsort(1)
    signs = torch.where(torch.rand(9, 8, generator=rng)<0.5, -1., 1.)
    x = torch.randn(9, 20, 4, generator=rng)
    transformed = layout.permute(w, p, signs)
    torch.testing.assert_close(layout.forward(w, x), layout.forward(transformed, x), atol=5e-7, rtol=1e-5)
    delta = torch.randn(w.shape, generator=rng)*0.02
    torch.testing.assert_close(layout.forward(w+delta, x),
        layout.forward(layout.permute(w+delta, p, signs), x), atol=5e-7, rtol=1e-5)
    with pytest.raises(ValueError):
        layout.permute(w, torch.zeros_like(p))


@pytest.mark.parametrize("dense", [False, True])
def test_paired_representations_use_same_task_and_initial_function(dense):
    raw = WeightSpaceBatch(config(num_envs=12, dense_features=dense))
    transformed = WeightSpaceBatch(replace(raw.config, permute_hidden=True, sign_symmetry=True))
    raw.reset()
    transformed.reset()
    torch.testing.assert_close(raw.context, transformed.context)
    torch.testing.assert_close(raw.probes, transformed.probes)
    assert not torch.equal(raw.weights, transformed.weights)
    torch.testing.assert_close(raw.scores, transformed.scores, atol=1e-6, rtol=1e-5)
    canonical = raw.layout.embed_linear(linear_controller(raw.spec, raw.context))
    target = controller_target(transformed.layout, transformed.weights, transformed.spec, transformed.context)
    # Sparse feature corruption can alter the inferred basis, so use intact
    # controller seeds to isolate the coordinate transformation property.
    p = torch.rand(12, 8).argsort(1)
    signs = torch.where(torch.rand(12, 8)<0.5, -1., 1.)
    seed = raw.layout.permute(canonical, p, signs)
    target = controller_target(raw.layout, seed, raw.spec, raw.context)
    torch.testing.assert_close(raw.layout.forward(canonical, raw.probes),
                               raw.layout.forward(target, raw.probes), atol=1e-6, rtol=1e-5)


def test_prompt_contains_real_transitions_and_no_generation_labels():
    session = EditingSession(config(sign_symmetry=True, permute_hidden=True))
    snapshot = session.snapshot()
    assert snapshot["policy"]["inputs"][0] == "absolute_x"
    assert snapshot["task_spec"]["goal"] == session.env.context[0, 4:6].tolist()
    assert "corruption" not in json.dumps(snapshot) and "clean_weights" not in json.dumps(snapshot)
    for transition in snapshot["behavior"]["transitions"]:
        state = torch.tensor(transition["state"])[None, None]
        action = torch.tensor(transition["action"])[None, None]
        expected = session.env.layout.forward(session.env.weights, state)
        torch.testing.assert_close(action, expected)
        pos, vel = control_step(state[..., :2], state[..., 2:], action, session.env.spec, session.env.context)
        torch.testing.assert_close(torch.cat((pos, vel), -1)[0, 0], torch.tensor(transition["next_state"]))


def test_grpo_context_rewards_match_real_edit_and_do_not_mutate_siblings():
    cfg = config(permute_hidden=True, sign_symmetry=True)
    reward = WeightEditReward(cfg)
    completions, seeds, prefixes = [], [3, 7, 3], [0, 2, 0]
    expected = []
    for seed, prefix in zip(seeds, prefixes):
        session = make_session(cfg, seed, prefix)
        reply = teacher_reply(session)
        completions.append(json.dumps(reply))
        session.edit(reply)
        expected.append(10*session.env.last_reward.item())
    results = reward(completions, seeds, prefixes)
    assert results == pytest.approx(expected, abs=1e-6)
    assert results[0] == pytest.approx(results[2])
    assert reward.session(3, 0).env.steps == 0


def test_private_protocol_counts_invalid_edits_and_rejects_unpaired_results():
    cfg = config(edit_budget=3)
    a, holdout, meta = prepare_case(cfg, 0, private_rollouts=16)
    assert not torch.equal(holdout[:, :8], a.env.probes)
    left = evaluate_case(a, holdout, meta, lambda s: "malformed")
    assert left["invalid_edits"] == 3 and left["evaluations_used"] == 4
    assert left["improvement"] == pytest.approx(0)
    b, private, metadata = prepare_case(cfg, 0, private_rollouts=16)
    right = evaluate_case(b, private, metadata, reference_editor("no_edit", 0))
    assert paired_difference([left], [right])["mean_final_score_difference"] == 0
    with pytest.raises(ValueError):
        paired_difference([left], [{**right, "scenario_digest": "different"}])
    with pytest.raises(ValueError):
        paired_difference([left], [{**right, "edit_budget": 9}])
    with pytest.raises(ValueError):
        paired_difference([left, left], [right, right])
    with pytest.raises(ValueError):
        paired_difference([left], [{**right, "evaluations_used": 999}])
    with pytest.raises(ValueError):
        paired_difference([left], [{**right, "final_private_score": float("nan")}])


def test_ood_public_model_baseline_beats_fixed_controller():
    report = run_suite(config(edit_budget=12), episodes=16, splits=("test_ood",),
                       editors=("fixed", "pd"), private_rollouts=32)
    records = report["records"]
    fixed = [r for r in records if r["editor"] == "fixed"]
    pd = [r for r in records if r["editor"] == "pd"]
    assert paired_difference(fixed, pd)["mean_final_score_difference"] > 0.1
    assert all(r["invalid_edits"] == 0 for r in records)


def test_generalization_single_and_batched_scores_match():
    env = WeightSpaceBatch(config(num_envs=7))
    obs, _ = env.reset()
    assert obs.shape == (7, env.observation_dim)
    from weight_space_env.tasks import score_policies
    for i in range(7):
        score = score_policies(env.layout, env.weights[i:i+1], env.task_ids[i:i+1],
            env.spec[i:i+1], env.probes[i:i+1], env.config.inner_horizon, env.context[i:i+1])
        torch.testing.assert_close(score[0], env.scores[i])


def test_dense_features_distribute_information_and_new_architecture_works():
    for hidden in (8, 16):
        env = WeightSpaceBatch(config(hidden=hidden, dense_features=True, num_envs=10))
        env.reset()
        first = env.weights[:, :4*hidden].view(10, hidden, 4)
        assert (first.abs().sum(-1)>0).all()
        assert env.observe().shape == (10, 7*hidden+2+52)
        assert torch.isfinite(env.scores).all() and not env.weights.requires_grad


def test_evaluation_split_cannot_be_used_for_training():
    pytest.importorskip("trl")
    from weight_space_env.grpo import train
    with pytest.raises(ValueError, match="split='train'"):
        train({"model": "this-must-not-be-loaded", "env": {"split": "test_ood"}})


def test_generalization_sft_teacher_is_nonharmful_and_does_not_spend_agent_queries():
    cfg = config(dense_features=True, permute_hidden=True, sign_symmetry=True)
    useful = 0
    for seed in range(12):
        session = make_session(cfg, seed, seed%3)
        weights, steps = session.env.weights.clone(), session.env.steps
        reply = teacher_reply(session)
        assert session.env.steps == steps and torch.equal(session.env.weights, weights)
        session.edit(reply)
        assert session.env.last_reward.item() >= -1e-6
        useful += session.env.last_reward.item() > 1e-6
    assert useful >= 6


def test_prefix_curriculum_is_reproducible_and_leaves_budget():
    from weight_space_env.language import dataset_rows
    cfg = config()
    rows = list(dataset_rows(cfg, 7, prefix_steps_max=2))
    assert [r["prefix_steps"] for r in rows] == [0, 1, 2, 0, 1, 2, 0]
    for row in rows:
        prompt = json.loads(row["prompt"][-1]["content"])
        assert prompt["remaining_edits"] == cfg.edit_budget-row["prefix_steps"]
    with pytest.raises(ValueError):
        list(dataset_rows(cfg, 1, prefix_steps_max=cfg.edit_budget))
