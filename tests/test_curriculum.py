from dataclasses import replace
import json

import pytest

from weight_space_env.meta.config import MetaConfig
from weight_space_env.meta.curriculum import TaskCurriculum
from weight_space_env.meta.llm_tasks import sample_text_task
from weight_space_env.meta.trials import TrialConfig,quality_gain
from weight_space_env.meta.trials import retention_penalty


def test_curriculum_floor_train_guard_and_exact_resume():
    cfg = MetaConfig(families=("affine","sinusoid"))
    scheduler = TaskCurriculum(cfg,{"enabled":True,"uniform_fraction":.4},seed=7)
    assert [scheduler.sample()[0] for _ in range(2)] == ["affine","sinusoid"]
    for _ in range(8):
        scheduler.observe("affine",[0.,0.])
        scheduler.observe("sinusoid",[-.2,.4])
    probabilities = scheduler.probabilities()
    assert min(probabilities) >= .4/2 and probabilities[1] > probabilities[0]
    other = TaskCurriculum(cfg,{"enabled":True,"uniform_fraction":.4},seed=0)
    other.load_state_dict(scheduler.state_dict())
    assert [scheduler.sample()[0] for _ in range(20)] == [other.sample()[0] for _ in range(20)]
    # A different mean on the next latent task is not learnability when all
    # candidates still achieve the same quality.
    silent = TaskCurriculum(cfg,{"enabled":True})
    silent.observe("affine",[.1,.1])
    silent.observe("affine",[.3,.3])
    assert silent.stats["affine"]["priority"] == 0.
    with pytest.raises(ValueError,match="train"):
        TaskCurriculum(replace(cfg,split="test_id"),{"enabled":True})
    with pytest.raises(ValueError,match="student identity"):
        TaskCurriculum(cfg,{"cells":[{"name":"x","family":"affine","backend_options":{"student":{}}}]})


def test_reward_relative_content_loss_and_accuracy_requirements():
    options = TrialConfig(reward_mode="relative_loss")
    initial = {"score":.01,"content_loss":4.,"loss":3.}
    final = {"score":.01,"content_loss":2.,"loss":3.}
    assert quality_gain(initial,final,options) == .5
    assert quality_gain(initial,{**final,"loss":.001},options) == .5  # EOS cannot change this reward
    assert quality_gain(initial,{**final,"content_loss":100.},options) == -1.
    mixed = replace(options,accuracy_weight=.25)
    with pytest.raises(ValueError,match="exact"):
        quality_gain(initial,final,mixed)
    assert quality_gain({**initial,"exact_match":0.},{**final,"exact_match":1.},mixed) == .625


@pytest.mark.parametrize("family",["classification","extraction"])
def test_new_task_schemas_and_ood_templates(family):
    cfg = MetaConfig(backend="llm_student",families=(family,),support_size=4,pool_size=3,feedback_size=4,query_size=8,
                     backend_options={"difficulty":2})
    task = sample_text_task(cfg,9,family)
    repeat = sample_text_task(cfg,9,family)
    assert task == repeat
    rows = [p for role in (task.support,task.pool,task.feedback,task.query) for p in role]
    assert len({r["input"] for r in rows}) == len(rows)
    if family == "classification":
        assert len({p["output"] for p in task.support}) == 4
    else:
        for row in rows:
            output = json.loads(row["output"])
            assert len(output) == 3 and list(output) == sorted(output)
    ood = sample_text_task(replace(cfg,split="test_ood"),9,family)
    assert ood.query != task.query
    marker = "Assign a label." if family == "classification" else "Please extract from"
    assert all(marker in p["input"] for p in ood.query)


@pytest.mark.parametrize("family",["knowledge","classification","extraction","rewrite"])
def test_support_noise_is_deterministic_and_keeps_evaluation_clean(family):
    cfg = MetaConfig(backend="llm_student",families=(family,),support_size=4,pool_size=3,feedback_size=4,query_size=6,
                     backend_options={"difficulty":1,"retention_size":2})
    clean = sample_text_task(cfg,52,family)
    noisy_cfg = replace(cfg,backend_options={**cfg.backend_options,"support_noise":.5})
    noisy = sample_text_task(noisy_cfg,52,family)
    assert noisy == sample_text_task(noisy_cfg,52,family)
    assert [r["input"] for r in clean.support] == [r["input"] for r in noisy.support]
    assert sum(a["output"] != b["output"] for a,b in zip(clean.support,noisy.support)) == 2
    assert clean.pool == noisy.pool and clean.feedback == noisy.feedback and clean.query == noisy.query
    assert clean.source == noisy.source and clean.retention == noisy.retention
    assert clean.description == noisy.description  # no noise-condition shortcut


def test_retention_penalty_is_one_sided_tolerated_and_bounded():
    opts = TrialConfig(retention_weight=.4,retention_tolerance=.02)
    def row(after):
        return {"retention":{"initial":{"content_loss":2.},"final":{"content_loss":after}}}
    assert retention_penalty(row(1.),opts) == 0.
    assert retention_penalty(row(2.02),opts) == 0.
    assert retention_penalty(row(2.4),opts) == pytest.approx(.4*.18)
    assert retention_penalty(row(100.),opts) == .4
    with pytest.raises(ValueError,match="probes"):
        retention_penalty({},opts)


def test_budget_profiles_expand_and_validate_without_mutating_config():
    from weight_space_env.meta.curriculum import cell_config
    cfg = MetaConfig(backend='harness', families=('knowledge',), backend_options={'evaluation_budget':9})
    settings = {'budget_profiles':[
        {'name':'low','overrides':{'gradient_budget':0},'resource_limits':{'evaluation_budget':0,'training_token_budget':512}},
        {'name':'high','overrides':{'gradient_budget':8},'resource_limits':{'evaluation_budget':4}}]}
    scheduler = TaskCurriculum(cfg, settings)
    assert [c['name'] for c in scheduler.cells] == ['knowledge@low','knowledge@high']
    a, b = [cell_config(cfg, c) for c in scheduler.cells]
    assert a.gradient_budget == 0 and b.gradient_budget == 8
    assert a.backend_options['evaluation_budget'] == 0
    assert cfg.backend_options == {'evaluation_budget':9}
    for limits in ({'training_token_budget':0}, {'evaluation_budget':33}, {'evaluation_budget':True}, {'student':{}}):
        with pytest.raises(ValueError, match='resource limit'):
            TaskCurriculum(cfg, {'budget_profiles':[{'name':'bad','resource_limits':limits}]})
    with pytest.raises(ValueError, match='only change resource'):
        TaskCurriculum(cfg, {'budget_profiles':[{'name':'bad','overrides':{'support_size':2}}]})
    with pytest.raises(ValueError, match='harness backend'):
        TaskCurriculum(MetaConfig(), {'budget_profiles':[{'name':'bad','resource_limits':{'evaluation_budget':1}}]})


def test_budget_profiles_override_mixture_child_caps():
    from weight_space_env.meta.curriculum import cell_config
    from weight_space_env.meta.mixture import backend_configs
    cfg = MetaConfig(backend='mixture', families=('harness/knowledge',), backend_options={
        'backends':{'harness':{'gradient_budget':99,'backend_options':{'evaluation_budget':9}}}})
    scheduler = TaskCurriculum(cfg, {'budget_profiles':[{'name':'low', 'overrides':{'gradient_budget':2},
        'resource_limits':{'evaluation_budget':1}}]})
    child = backend_configs(cell_config(cfg, scheduler.cells[0]))['harness']
    assert child.gradient_budget == 2
    assert child.backend_options['evaluation_budget'] == 1
    assert cfg.backend_options['backends']['harness']['gradient_budget'] == 99


def test_budget_evaluation_pairs_seeds_and_writes_separate_reports(tmp_path):
    from weight_space_env.meta.trial_evaluation import run_cells, baseline, write_run, compare
    cfg = MetaConfig(families=('affine',), hidden=4, query_size=4)
    scheduler = TaskCurriculum(cfg, {'budget_profiles':[
        {'name':'low','overrides':{'gradient_budget':0}},
        {'name':'high','overrides':{'gradient_budget':4}}]})
    report = run_cells(cfg, TrialConfig(episodes=1), lambda:baseline('noop'), scheduler.cells, cases=2)
    rows = report['records']
    assert len({r['case_id'] for r in rows}) == 4
    assert [r['seed'] for r in rows[:2]] == [r['seed'] for r in rows[2:]]
    assert [r['last_query_score'] for r in rows[:2]] == [r['last_query_score'] for r in rows[2:]]
    assert rows[0]['budget_caps']['gradients'] == 0
    assert rows[2]['budget_caps']['gradients'] == 4
    # Different resource settings must not silently enter the equal-budget comparator.
    with pytest.raises(ValueError):
        compare(rows[:2], rows[2:])
    write_run(report, tmp_path)
    saved = json.loads((tmp_path/'budget_scorecards.json').read_text())
    assert set(saved) == {'low','high'}
    assert all(s['validation']['coverage_complete'] for s in saved.values())


def test_noise_budget_product_preserves_latent_task_and_clean_evaluation():
    from weight_space_env.meta.curriculum import cell_config
    cfg = MetaConfig(backend='harness', families=('classification',), support_size=4)
    scheduler = TaskCurriculum(cfg, {'noise_profiles':[
        {'name':'clean','support_noise':0.}, {'name':'noisy','support_noise':.5}],
        'budget_profiles':[{'name':'low','overrides':{'gradient_budget':1}},
                           {'name':'high','overrides':{'gradient_budget':4}}]})
    assert len(scheduler.cells) == 4
    assert len({c['name'] for c in scheduler.cells}) == 4
    assert len({c['seed_group'] for c in scheduler.cells}) == 1
    tasks = [sample_text_task(cell_config(cfg,c),42,'classification') for c in scheduler.cells]
    assert tasks[0] == tasks[1] and tasks[2] == tasks[3]
    assert sum(a['output'] != b['output'] for a,b in zip(tasks[0].support,tasks[2].support)) == 2
    for task in tasks[1:]:
        assert task.query == tasks[0].query and task.feedback == tasks[0].feedback
        assert task.description == tasks[0].description and task.source == tasks[0].source
    for noise in (-1, float('nan'), True, 1.1):
        with pytest.raises(ValueError,match='support_noise'):
            TaskCurriculum(cfg, {'noise_profiles':[{'name':'bad','support_noise':noise}]})
    with pytest.raises(ValueError,match='text student'):
        TaskCurriculum(MetaConfig(), {'noise_profiles':[{'name':'clean','support_noise':0.}]})
