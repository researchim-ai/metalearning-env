from dataclasses import replace
import json

import pytest

from weight_space_env.meta import MetaConfig
from weight_space_env.meta.ablations import variants,run_suite
from weight_space_env.meta.stream_memory import OPS,memory_policy
from weight_space_env.meta.trials import TrialConfig


def config():
    return MetaConfig(backend='stream_memory',families=('delayed_recall','fact_revision'),allowed_ops=OPS,
                      action_budget=40,gradient_budget=0,example_budget=0,label_budget=0)


def test_applicable_variants_never_enable_disabled_features():
    cfg=MetaConfig(backend='harness',backend_options={'enable_training':True,'checkpoint_slots':2})
    assert set(variants(cfg,TrialConfig()))=={'no_handoff','no_text_memory','frozen_feedback','no_checkpoints','harness_only','weights_only','no_adaptation','no_train_selection'}
    options=TrialConfig(memory_mode='none',feedback_mode='frozen',checkpoint_mode='disabled',adaptation_mode='neither')
    assert variants(cfg,options)=={}
    assert set(variants(config(),TrialConfig()))=={'no_handoff','no_text_memory','no_storage','no_memory_channels'}


def test_memory_suite_balanced_direction_and_identical_cells(tmp_path):
    cells=[{'name':f,'family':f} for f in config().families]
    result=run_suite(config(),TrialConfig(episodes=1,memory_chars=0),lambda:memory_policy,tmp_path,
                     cases=2,splits=('test_id','test_ood'),cells=cells,use_cells=True)
    assert result['status']=='complete'
    assert list(result['runs'])==['reference','no_storage']
    assert result['runs']['reference']['cases']==8
    comparison=result['comparisons']['no_storage']
    assert comparison['micro']['last_query_score']['mean_paired_difference']==1
    assert comparison['balanced']['by_split']['test_ood']['metrics']['last_query_score']['macro_mean']==1
    stored=json.loads((tmp_path/'suite.json').read_text())
    assert stored==json.loads(json.dumps(result))
    assert (tmp_path/'no_storage'/'scorecard.json').exists()


def test_invalid_selection_does_not_run_policy(tmp_path):
    def forbidden():
        pytest.fail('must validate before sampling')
    with pytest.raises(ValueError,match='applicable'):
        run_suite(config(),TrialConfig(),forbidden,tmp_path,selected=['weights_only'])
    assert not (tmp_path/'suite.json').exists()


def test_partial_failure_records_completed_reference(tmp_path):
    def factory():
        def policy(obs):
            if not obs['storage']['enabled']:
                raise RuntimeError('intentional failure')
            return memory_policy(obs)
        return policy
    with pytest.raises(RuntimeError,match='intentional'):
        run_suite(config(),TrialConfig(episodes=1,memory_chars=0),factory,tmp_path,cases=1)
    manifest=json.loads((tmp_path/'suite.json').read_text())
    assert manifest['status']=='failed' and manifest['failed_variant']=='no_storage'
    assert list(manifest['runs'])==['reference']
    assert (tmp_path/'reference'/'episodes.jsonl').exists()


def test_mixture_reports_only_affected_backend_and_missing_coverage(tmp_path):
    from weight_space_env.meta.universal import universal_baseline
    cfg=MetaConfig(backend='mixture',families=('supervised/affine','stream_memory/delayed_recall'),
        backend_options={'backends':{'supervised':{'action_budget':1},
            'stream_memory':{'allowed_ops':OPS,'action_budget':30}}})
    opts=TrialConfig(episodes=1,memory_chars=0)
    result=run_suite(cfg,opts,universal_baseline,tmp_path/'covered',cases=2,selected=['no_storage'])
    affected=result['comparisons']['no_storage']['affected_backend']
    assert affected['cases']==1
    assert affected['balanced']['by_split']['test_id']['metrics']['last_query_score']['macro_mean']==1
    missing=run_suite(cfg,opts,universal_baseline,tmp_path/'missing',cases=1,selected=['no_storage'])
    assert missing['comparisons']['no_storage']['affected_backend']['balanced'] is None
    assert not missing['runs']['reference']['scorecard']['test_id']['coverage_complete']
