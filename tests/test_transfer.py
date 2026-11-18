import copy
import json

import pytest

from weight_space_env.meta.transfer import make_protocol,validate_transfer,write_protocol


def root():
    return {'meta_env':{'backend':'mixture','families':['harness/knowledge','llm_student/knowledge','agent/boolean_rule'],
        'backend_options':{'backends':{'harness':{},'llm_student':{},'agent':{}}}},
        'sft_cache':'old-cache.json','curriculum':{'enabled':True,'pilot_path':'old-pilot.json',
            'cells':[{'name':f,'family':f} for f in ['harness/knowledge','llm_student/knowledge','agent/boolean_rule']]}}


def test_shared_generators_are_held_out_together_and_config_is_immutable():
    source=root(); original=copy.deepcopy(source)
    configs=make_protocol(source,['harness/knowledge'])
    assert source==original
    assert configs['train']['meta_env']['families']==['agent/boolean_rule']
    assert configs['test_unseen']['meta_env']['families']==['harness/knowledge','llm_student/knowledge']
    assert set(configs['train']['meta_env']['backend_options']['backends'])=={'agent'}
    assert 'sft_cache' not in configs['train'] and 'pilot_path' not in configs['train']['curriculum']
    assert len(configs['train']['curriculum']['cells'])==1
    assert configs['test_unseen']['meta_env']['split']=='test_id'
    assert not configs['test_unseen']['curriculum']['enabled']


def test_training_guard_rejects_eval_roles_and_injected_curriculum():
    configs=make_protocol(root(),['harness/knowledge'])
    validate_transfer(configs['train'],training=True)
    for role in ('validation_seen','test_unseen'):
        with pytest.raises(ValueError,match='cannot be used for training'):
            validate_transfer(configs[role],training=True)
    bad=copy.deepcopy(configs['train'])
    bad['curriculum']['cells'].append({'name':'leak','family':'harness/knowledge'})
    with pytest.raises(ValueError,match='leaks'):
        validate_transfer(bad,training=True)
    bad=copy.deepcopy(configs['train']);bad['meta_env']['families'].append('harness/knowledge')
    with pytest.raises(ValueError,match='partition'):
        validate_transfer(bad,training=True)


def test_adapter_provenance_required_and_checked(tmp_path):
    configs=make_protocol(root(),['harness/knowledge'])
    with pytest.raises(ValueError,match='provenance'):
        validate_transfer(configs['test_unseen'],adapter=tmp_path)
    path=tmp_path/'experiment.json'
    path.write_text(json.dumps(configs['train']))
    validate_transfer(configs['test_unseen'],adapter=tmp_path)
    path.write_text(json.dumps(make_protocol(root(),['agent/boolean_rule'])['train']))
    with pytest.raises(ValueError,match='different transfer'):
        validate_transfer(configs['test_unseen'],adapter=tmp_path)


def test_transfer_writer_and_empty_partition_rejection(tmp_path):
    with pytest.raises(ValueError):
        make_protocol(root(),['unknown'])
    with pytest.raises(ValueError,match='remain'):
        make_protocol(root(),['harness/knowledge','agent/boolean_rule'])
    result=write_protocol(root(),['harness/knowledge'],tmp_path/'protocol')
    assert len(result['heldout_families'])==2
    assert (tmp_path/'protocol'/'validation_seen.json').exists()
    with pytest.raises(FileExistsError):
        write_protocol(root(),['harness/knowledge'],tmp_path/'protocol')


def test_policy_repair_tasks_and_direct_training_entry_guard(monkeypatch):
    cfg={'meta_env':{'backend':'policy_repair','policy_env':{'tasks':['reach','stabilize']}}}
    generated=make_protocol(cfg,['reach'])
    assert generated['train']['meta_env']['policy_env']['tasks']==['stabilize']
    from weight_space_env.meta.interactive_training import train_interactive
    with pytest.raises(ValueError,match='cannot be used for training'):
        train_interactive(generated['test_unseen'])


def test_transfer_filters_inner_sequence_pool_and_rejects_injected_hidden_family():
    root={'meta_env':{'backend':'continual_harness','families':['knowledge','rewrite','extraction'],
        'backend_options':{'sequence_mode':'shuffle','sequence_families':['knowledge','rewrite','extraction']}}}
    result=make_protocol(root,['extraction'])
    assert result['train']['meta_env']['backend_options']['sequence_families']==['knowledge','rewrite']
    assert result['test_unseen']['meta_env']['backend_options']['sequence_families']==['extraction']
    bad=copy.deepcopy(result['train'])
    bad['meta_env']['backend_options']['sequence_families'].append('extraction')
    with pytest.raises(ValueError,match='partition'):
        validate_transfer(bad,training=True)


def test_transfer_filters_nested_sequence_pool_and_requires_declared_exposure():
    root={'meta_env':{'backend':'mixture','families':['continual_harness/knowledge','continual_harness/rewrite','harness/knowledge'],
        'backend_options':{'backends':{'continual_harness':{'backend_options':{
            'sequence_mode':'cycle','sequence_families':['knowledge','rewrite']}},'harness':{}}}}}
    result=make_protocol(root,['harness/knowledge'])
    pool=result['train']['meta_env']['backend_options']['backends']['continual_harness']['backend_options']['sequence_families']
    assert pool==['rewrite']
    root['meta_env']['backend_options']['backends']['continual_harness']['backend_options']['sequence_families'].append('extraction')
    with pytest.raises(ValueError,match='Declare every sequence'):
        make_protocol(root,['harness/knowledge'])
