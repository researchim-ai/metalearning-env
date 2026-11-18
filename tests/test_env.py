from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from weight_space_env import EnvConfig, WeightSpaceBatch, WeightSpaceEnv
from weight_space_env.policy import PolicyLayout
from weight_space_env.session import EditingSession
from weight_space_env.train import advantages


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def test_gym_contract():
    check_env(WeightSpaceEnv(EnvConfig(rollouts=4, inner_horizon=4)), skip_render_check=True)
    env = gym.make("WeightSpace-v0", tasks=("bandit",), edit_budget=1)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (45,)
    assert env.step(np.zeros(10, dtype=np.float32))[2:4] == (True, False)


@pytest.mark.parametrize("hidden", [0, 8])
def test_policy_layout_matches_torch_modules(hidden):
    layout = PolicyLayout(hidden)
    weights = torch.randn(3, layout.size)
    x = torch.randn(3, 5, 4)
    for row in range(3):
        z = x[row]
        tensors = [weights[row, t["start"]:t["stop"]].reshape(t["shape"]) for t in layout.tensors()]
        for w, b in zip(tensors[::2], tensors[1::2]):
            z = torch.tanh(torch.nn.functional.linear(z, w, b))
        torch.testing.assert_close(z, layout.forward(weights, x)[row])


def test_seed_reproducibility_and_noop():
    config = EnvConfig(num_envs=7, inner_horizon=4)
    a, b = WeightSpaceBatch(config), WeightSpaceBatch(config)
    oa, ia = a.reset()
    ob, ib = b.reset()
    torch.testing.assert_close(oa, ob)
    _, reward, _, _ = a.step(torch.zeros_like(a.weights))
    assert torch.count_nonzero(reward) == 0
    assert not oa.requires_grad
    assert torch.equal(ia["score"], ib["score"])


def test_invalid_actions_are_atomic_and_budget_is_enforced():
    env = WeightSpaceBatch(EnvConfig(num_envs=2, edit_budget=1))
    with pytest.raises(RuntimeError):
        env.step(torch.zeros(2, 10))
    env.reset()
    before = env.weights.clone()
    for action in [torch.zeros(1, 10), torch.full((2, 10), float("nan"))]:
        with pytest.raises(ValueError):
            env.step(action)
        assert env.steps == 0 and torch.equal(before, env.weights)
    _, _, done, info = env.step(torch.ones_like(before)*100)
    assert done.all() and info["evaluations"] == 2
    assert (env.weights-before).abs().max() <= 0.250001
    with pytest.raises(RuntimeError):
        env.step(torch.zeros_like(before))


def test_reward_telescopes_and_observations_are_snapshots():
    env = WeightSpaceBatch(EnvConfig(num_envs=4, edit_budget=3, edit_penalty=0))
    first, _ = env.reset()
    snapshot = first.clone()
    total = torch.zeros(4)
    for _ in range(3):
        _, reward, _, _ = env.step(torch.randn_like(env.weights))
        total += reward
    torch.testing.assert_close(total, env.scores-env.initial_scores)
    torch.testing.assert_close(first, snapshot)


@pytest.mark.parametrize("task", ["bandit", "reach", "stabilize"])
def test_known_weight_program_improves_private_rollouts(task):
    env = WeightSpaceBatch(EnvConfig(num_envs=64, tasks=(task,), init_std=0, edit_penalty=0))
    env.reset()
    private = torch.rand(64, 64, 4, generator=torch.Generator().manual_seed(900))*2-1
    initial = env._score(env.weights, private)
    target = torch.zeros_like(env.weights)
    if task == "bandit":
        target[:, :8] = env.spec[:, 3:11]
    else:
        target[:, 0] = target[:, 5] = -1.5
        target[:, 2] = target[:, 7] = -1.2
    for _ in range(8):
        env.step((target-env.weights)/env.config.edit_scale)
    final = env._score(env.weights, private)
    assert (final-initial).mean() > 0.1
    if task == "bandit":
        torch.testing.assert_close(final, torch.ones(64))


def test_batch_and_single_row_equivalence():
    env = WeightSpaceBatch(EnvConfig(num_envs=6, hidden=4))
    env.reset()
    from weight_space_env.tasks import score_policies
    for i in range(6):
        score = score_policies(env.layout, env.weights[i:i+1], env.task_ids[i:i+1],
                               env.spec[i:i+1], env.probes[i:i+1], env.config.inner_horizon)
        torch.testing.assert_close(score[0], env.scores[i])


def test_json_edit_validation_and_isolation():
    session = EditingSession(EnvConfig(edit_budget=1))
    state = session.snapshot()
    state["policy"]["weights"][0] = 100
    assert session.env.weights[0, 0] != 100
    for reply in [{"updates": [{"index": 0, "delta": float("nan")}]},
                  {"updates": [{"index": 0, "delta": 0.1}]*2},
                  {"updates": [{"index": True, "delta": 0.1}]}]:
        with pytest.raises(ValueError):
            session.edit(reply)
        assert session.env.steps == 0
    assert session.edit({"updates": []})["remaining_edits"] == 0
    with pytest.raises(RuntimeError):
        session.edit({"updates": []})


def test_gae_terminal_budget_has_zero_bootstrap():
    r = torch.tensor([[1.0], [2.0], [3.0]])
    v = torch.tensor([[0.5], [0.2], [0.1]])
    adv, returns = advantages(r, v, lam=1)
    torch.testing.assert_close(returns, torch.tensor([[6.0], [5.0], [3.0]]))
    torch.testing.assert_close(adv, returns-v)


def test_checkpoint_roundtrip(tmp_path):
    from weight_space_env.agent import Editor, load_editor
    model = Editor(45, 10, 16)
    path = tmp_path / "editor.pt"
    torch.save({"model_config": {"observation_dim": 45, "action_dim": 10, "width": 16},
                "model": model.state_dict()}, path)
    loaded, _ = load_editor(path)
    x = torch.randn(2, 45)
    torch.testing.assert_close(model(x), loaded(x))
