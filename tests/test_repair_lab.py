from dataclasses import replace
import json

import pytest
import torch

from weight_space_env.meta import MetaConfig,create_episode
from weight_space_env.meta.repair_lab import OPS
from weight_space_env.meta.trials import TrialConfig,trial_observation,run_trial
from weight_space_env.meta.universal import universal_baseline
from weight_space_env.meta.interactive_training import interactive_sft_rows
from weight_space_env.meta.transfer import family_group


def config(fault='head_flip'):
    return MetaConfig(backend='repair_lab',families=('affine',),allowed_ops=OPS,label_budget=0,
                      action_budget=9,backend_options={'fault':fault,'optimizer_rules':True})


def test_restore_includes_optimizer_without_refunding_budgets():
    e=create_episode(config(),13)
    update={'op':'train','optimizer':'adam','steps':2}
    assert e.step(update)['valid']
    e.step({'op':'checkpoint','slot':0})
    saved=e.clone()
    e.step(update)
    e.step({'op':'restore','slot':0})
    assert torch.equal(e.learner.weights,saved.learner.weights)
    assert e.gradient_steps==4 and e.actions_used==4
    e.step(update)
    saved.step(update)
    assert torch.equal(e.learner.weights,saved.learner.weights)
    assert e.total_cost>saved.total_cost
    e.step({'op':'reset'})
    assert torch.equal(e.learner.weights,e.learner.initial_weights)
    assert not torch.equal(e.learner.weights,e._clean)
    assert not e.step({'op':'restore','slot':True})['valid']
    assert not e.step({'op':'label','ids':[0]})['valid']


def test_repair_feedback_and_private_query_are_isolated(monkeypatch):
    cfg=config()
    e=create_episode(cfg,11)
    assert family_group(cfg,'affine')==family_group(replace(cfg,backend='supervised'),'affine')
    e.step({'op':'train','steps':4})
    e.step({'op':'checkpoint','slot':0})
    obs=trial_observation(e,TrialConfig(feedback_mode='frozen'),0,'')
    assert obs['experiments']['saved_feedback']['0']==e.initial_feedback
    assert 'unlabeled_pool' not in obs and 'head_flip' not in json.dumps(obs)
    calls=[]
    def policy(obs):
        calls.append(obs)
        return universal_baseline()(obs)
    other=create_episode(cfg,11)
    original=other.task.metrics
    def guard(pred,labels):
        if len(labels)==cfg.query_size:
            assert len(calls)>=12
        return original(pred,labels)
    monkeypatch.setattr(other.task,'metrics',guard)
    result=run_trial(other,policy,TrialConfig(episodes=2))
    assert result['invalid_actions']==0
    assert result['initial_damage']-result['last_repair_gap']==pytest.approx(result['episodes'][-1]['query_gain'])


def test_clean_control_and_disabled_checkpoints():
    e=create_episode(config('clean'),1)
    row=run_trial(e,universal_baseline(),TrialConfig(episodes=1,checkpoint_mode='disabled'))
    assert row['initial_damage']==0 and row['invalid_actions']==0
    assert all(t['reply']['action']['op'] not in ('checkpoint','restore') for t in row['trajectory'])
    rows=list(interactive_sft_rows(config(),TrialConfig(episodes=1),1))
    actions=[json.loads(r['completion'][0]['content'])['action']['op'] for r in rows]
    assert actions[:5]==['checkpoint','train','checkpoint','restore','train']
