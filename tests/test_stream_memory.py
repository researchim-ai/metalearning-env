import copy
from dataclasses import replace
import json

import pytest

from weight_space_env.meta import MetaConfig, create_episode
from weight_space_env.meta.stream_memory import DESCRIPTIONS, OPS, memory_policy
from weight_space_env.meta.trials import TrialConfig, run_trial
from weight_space_env.meta.trial_evaluation import run, compare


def config(family='delayed_recall', **options):
    return MetaConfig(backend='stream_memory',families=(family,),allowed_ops=OPS,action_budget=64,
                      gradient_budget=0,example_budget=0,label_budget=0,backend_options=options)


@pytest.mark.parametrize('family', DESCRIPTIONS)
@pytest.mark.parametrize('split', ['train','test_id','test_ood'])
def test_public_teacher_and_storage_ablation(family,split):
    cfg=replace(config(family,difficulty=2),split=split)
    options=TrialConfig(episodes=1,memory_chars=0,history_actions=0)
    enabled=run(cfg,options,lambda:memory_policy,cases=2,splits=(split,))
    disabled=run(cfg,replace(options,storage_mode='disabled'),lambda:memory_policy,cases=2,splits=(split,))
    assert all(r['last_query_score']==1 and r['invalid_actions']==0 for r in enabled['records'])
    assert all(r['last_query_score']==0 for r in disabled['records'])
    assert compare(disabled['records'],enabled['records'])['last_query_score']['mean_paired_difference']==1


def test_context_disappears_and_read_result_expires():
    e=create_episode(config(),12)
    first=e.snapshot()['current_event']
    e.step({'op':'put',**first})
    e.step({'op':'advance'})
    assert first['value'] not in json.dumps(e.snapshot())
    e.step({'op':'get','key':first['key']})
    assert e.snapshot()['storage']['read_result']['record']['value']==first['value']
    e.step({'op':'advance'})
    assert first['value'] not in json.dumps(e.snapshot())
    branch=e.clone()
    branch.step({'op':'delete','key':first['key']})
    assert first['key'] in e.store and first['key'] not in branch.store


def test_storage_capacity_atomicity_and_invalid_actions_cost():
    e=create_episode(config(memory_slots=1,storage_chars=16),1)
    assert e.step({'op':'put','key':'a','value':'123','revision':0})['valid']
    state=copy.deepcopy(e.store)
    assert not e.step({'op':'put','key':'b','value':'456','revision':0})['valid']
    assert not e.step({'op':'put','key':'a','value':'x'*30,'revision':0})['valid']
    assert not e.step({'op':'put','key':'a','value':'x','revision':True})['valid']
    assert e.store==state and e.invalid_actions==3
    assert e.total_cost==pytest.approx(4*e.config.action_cost+3*e.config.invalid_cost)
    e.step({'op':'delete','key':'a'})
    assert e.step({'op':'put','key':'b','value':'456','revision':0})['valid']


def test_no_correctness_feedback_or_terminal_label_leak():
    e=create_episode(config('fact_revision'),9)
    calls=[]
    def policy(obs):
        calls.append(obs)
        assert obs['feedback']=={'score':0.}
        assert '_labels' not in obs and '_stream' not in obs
        return memory_policy(obs)
    # Clones invoke finish only after both attempts; protect via class patch below.
    from unittest.mock import patch
    from weight_space_env.meta.stream_memory import StreamMemoryEpisode
    finish=StreamMemoryEpisode.finish
    def checked(self):
        assert len(calls)>0 and calls[-1]['phase']=='answer'
        assert sum(o['phase']=='study' and o['progress']['events_seen']==1 for o in calls)>=2
        return finish(self)
    with patch.object(StreamMemoryEpisode,'finish',checked):
        result=run_trial(e,policy,TrialConfig(episodes=2,memory_chars=0))
    assert result['last_query_score']==1
    assert create_episode(config('fact_revision'),9).fingerprint==e.fingerprint
    assert create_episode(replace(config('fact_revision'),split='test_id'),9).fingerprint!=e.fingerprint


def test_sft_and_mixture_use_public_memory_policy():
    from weight_space_env.meta.interactive_training import interactive_sft_rows, student_runtime_config
    cfg=config()
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1,memory_chars=0),1))
    ops=[json.loads(r['completion'][0]['content'])['action']['op'] for r in rows]
    assert {'put','get','advance','answer'}<=set(ops)
    assert all(json.loads(r['completion'][0]['content'])['memory']=='' for r in rows)
    mixture=MetaConfig(backend='mixture',families=('stream_memory/delayed_recall',),
        backend_options={'backends':{'stream_memory':{'allowed_ops':OPS,'action_budget':32}}})
    prototype=create_episode(mixture,2)
    assert run_trial(prototype,memory_policy,TrialConfig(episodes=1,memory_chars=0))['last_query_score']==1
    assert run_trial(prototype,memory_policy,TrialConfig(episodes=1,memory_chars=0,storage_mode='disabled'))['last_query_score']==0
    assert student_runtime_config({'meta_env':{'backend':'stream_memory','families':['delayed_recall']}})['student_runtime_identity']['stream_memory_revision']
