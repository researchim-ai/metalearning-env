import copy
from dataclasses import replace
import json

import pytest

from weight_space_env.meta.agent_tasks import FAMILIES,specification,predict,metrics
from weight_space_env.meta.agent_baselines import agent_policy
from weight_space_env.meta.backends import create_episode
from weight_space_env.meta.config import MetaConfig
from weight_space_env.meta.trials import TrialConfig,run_trial


def config(family="tool_calibration",**kwargs):
    return MetaConfig(backend="agent",families=(family,),support_size=1,feedback_size=12,query_size=64,
        action_budget=12,gradient_budget=0,example_budget=0,label_budget=0,
        allowed_ops=("probe","deploy","reset","stop"),backend_options={"probe_budget":9},**kwargs)


@pytest.mark.parametrize("family",FAMILIES)
def test_public_information_gain_baseline_fits_each_mechanism(family):
    proto = create_episode(config(family),17)
    report = run_trial(proto,agent_policy(),TrialConfig(episodes=2))
    assert report["invalid_actions"] == 0
    assert report["last_query_score"] == pytest.approx(1.)
    assert report["backend_usage"]["probes"] <= 18
    assert report["meta_return"] == pytest.approx(report["weighted_query_gain"]-report["cost"])
    assert proto.actions_used == 0 and not proto.done


@pytest.mark.parametrize("family",FAMILIES)
def test_splits_are_deterministic_and_private_snapshots_do_not_mutate_task(family):
    cfg = config(family)
    a,b = create_episode(cfg,7),create_episode(cfg,7)
    other = create_episode(replace(cfg,split="test_ood"),7)
    assert a.fingerprint == b.fingerprint and a.snapshot() == b.snapshot()
    assert a.fingerprint != other.fingerprint
    obs = a.snapshot()
    assert not {"latent","_latent","query","_query"}.intersection(obs)
    obs["probe_menu"][0]["input"] = "mutated"
    assert a.snapshot()["probe_menu"][0]["input"] != "mutated"
    branch = a.clone()
    assert branch.step({"op":"probe","id":0})["valid"]
    assert len(branch.experiments) == 1 and not a.experiments


def test_retrieval_memory_improves_later_attempt_with_insufficient_single_attempt_budget():
    cfg = replace(config("memory_retrieval"),action_budget=4,backend_options={"probe_budget":2})
    proto = create_episode(cfg,19)
    memory = run_trial(proto,agent_policy(),TrialConfig(episodes=2))
    none = run_trial(proto,agent_policy(),TrialConfig(episodes=2,memory_mode="none"))
    assert memory["episodes"][1]["final_query"]["score"] > memory["episodes"][0]["final_query"]["score"]
    assert none["episodes"][0]["final_query"] == none["episodes"][1]["final_query"]
    assert memory["last_query_score"] > none["last_query_score"]


def test_interventions_disambiguate_observationally_identical_models():
    spec = specification("causal_intervention")
    a,b = {"a":1,"b":2,"c":0},{"a":2,"b":1,"c":0}
    for z in (-1,0,1):
        assert predict(spec,a,[z,z]) == predict(spec,b,[z,z])
    assert predict(spec,a,[1,0]) != predict(spec,b,[1,0])
    assert metrics(spec,a,b,[-1,0,1])["score"] < 1.


def test_change_point_query_regime_cannot_be_selected_by_stopping_early():
    proto = create_episode(config("change_point_bandit"),22)
    early,late = proto.clone(),proto.clone()
    early.step({"op":"stop"})
    for _ in range(4):
        late.step({"op":"probe","id":0})
    late.step({"op":"stop"})
    assert early.finish()["final_query"] == late.finish()["final_query"]


def test_public_feedback_does_not_expose_future_regime_before_the_change():
    proto = create_episode(config("change_point_bandit"),22)
    a,b = proto.clone(),proto.clone()
    a._latent = {"before":2,"after":0}
    b._latent = {"before":2,"after":1}
    assert a._public_feedback() == b._public_feedback()
    a.probes_used = b.probes_used = 2
    assert a._public_feedback() != b._public_feedback()


def test_invalid_commands_cost_budget_and_reset_cannot_rewind_probe_clock():
    episode = create_episode(config("change_point_bandit"),23)
    event = episode.step({"op":"probe","id":True})
    assert not event["valid"] and episode.actions_used == 1 and episode.probes_used == 0
    assert episode.total_cost > episode.config.action_cost
    assert episode.step({"op":"probe","id":0})["valid"]
    cost = episode.total_cost
    episode.step({"op":"reset"})
    assert episode.probes_used == 1 and len(episode.experiments) == 1 and episode.total_cost > cost
    original = copy.deepcopy(episode.model)
    assert not episode.step({"op":"deploy","hypothesis":{"before":float("nan"),"after":0}})["valid"]
    assert episode.model == original


def test_query_evaluation_is_deferred_until_all_attempt_actions_finish(monkeypatch):
    import weight_space_env.meta.agent_session as module
    episode = create_episode(config(),25)
    original,calls = module.metrics,[]
    def evaluate(spec,model,latent,inputs):
        if inputs == episode._query:
            assert len(calls) == 2
        return original(spec,model,latent,inputs)
    monkeypatch.setattr(module,"metrics",evaluate)
    def policy(obs):
        calls.append(obs)
        return {"action":{"op":"stop"},"memory":""}
    run_trial(episode,policy,TrialConfig(episodes=2))


def test_agent_teacher_memory_labels_are_causal_and_reused_on_next_attempt():
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    rows = list(interactive_sft_rows(config(),TrialConfig(episodes=2),1,seed_start=17))
    second = [r for r in rows if json.loads(r["prompt"][-1]["content"])["trial"]["attempt"] == 2]
    assert second
    obs = json.loads(second[0]["prompt"][-1]["content"])
    assert json.loads(obs["trial"]["memory"])["identified"]
    assert json.loads(second[0]["completion"][0]["content"])["action"]["op"] == "deploy"


def test_planning_scores_real_execution_and_capacity_constrained_reward():
    from weight_space_env.meta.agent_tasks import allocation
    nav = specification("hidden_navigation")
    truth = {"moves":[-1,1,2]}
    assert metrics(nav,truth,truth,[[0,2],[1,4]])["score"] == 1.
    assert metrics(nav,{"moves":[2,1,-1]},truth,[[0,2],[1,4]])["score"] < 1.
    chosen = allocation((1.,4.),(1,2),3)
    assert sum(a*b for a,b in zip(chosen,(1,2))) <= 3
    spec = {"family":"budget_allocation","item_costs":[1,2],"capacity":3}
    outcome = metrics(spec,{"values":[1.,4.]},{"values":[3.,1.]},[3])
    assert outcome["score"] == pytest.approx(4/9)
