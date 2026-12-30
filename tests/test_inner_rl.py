from dataclasses import replace
import json

import numpy as np
import pytest

from weight_space_env.meta import MetaConfig, create_episode
from weight_space_env.meta.inner_rl import OPS, DESCRIPTIONS
from weight_space_env.meta.interactive_training import interactive_sft_rows
from weight_space_env.meta.trials import TrialConfig, run_trial
from weight_space_env.meta.universal import universal_baseline


def config():
    return MetaConfig(backend='inner_rl',families=tuple(DESCRIPTIONS),allowed_ops=OPS,
                      output_dim=3,action_budget=6,gradient_budget=32,example_budget=512)


@pytest.mark.parametrize('family',DESCRIPTIONS)
def test_inner_learning_is_reproducible_and_generalizes(family):
    results=[]
    for seed in range(8):
        e=create_episode(config(),seed,family)
        row=run_trial(e,universal_baseline(),TrialConfig(episodes=1))
        assert not e.weights.any()
        assert row['gradient_examples']==512 and row['invalid_actions']==0
        results.append(row['weighted_query_gain'])
        again=run_trial(e,universal_baseline(),TrialConfig(episodes=1))
        assert again['last_query_score']==row['last_query_score']
    assert np.mean(results)>.15


def test_inner_reset_and_bad_actions_cannot_refund_or_change_draws():
    e=create_episode(config(),1,'hidden_bandit')
    other=e.clone()
    act={'op':'train','features':'linear','steps':2}
    for bad in ({'steps':True},{'batch_size':257},{'epsilon':float('nan')},{'steps':33}):
        assert not e.step({**act,**bad})['valid']
    assert e.gradient_steps==0 and e.actions_used==4
    e.step(act)
    other.step(act)
    np.testing.assert_array_equal(e.weights,other.weights)
    assert e.weights[:4].any() and not e.weights[4:].any()
    assert sum(e.diagnostics['arm_counts'])==32
    e.step({'op':'reset'})
    assert not e.weights.any() and e.gradient_examples==32 and e.done
    assert e.feedback==e.initial_feedback


def test_inner_private_query_and_mixture_sft():
    e=create_episode(config(),3,'hidden_bandit')
    other=e.clone()
    other._query=None
    for _ in range(2):
        assert other.snapshot()==e.snapshot()
        act=universal_baseline()(e.snapshot())['action']
        assert other.step(act)==e.step(act)
    assert '_linear' not in e.snapshot()
    mix=replace(config(),backend='mixture',families=('inner_rl/hidden_bandit',),
                backend_options={'backends':{'inner_rl':{}}})
    rows=list(interactive_sft_rows(mix,TrialConfig(episodes=1),1))
    actions=[json.loads(r['completion'][0]['content'])['action'] for r in rows]
    assert actions[0]['features']=='both' and actions[-1]['op']=='stop'
    assert run_trial(create_episode(mix,7),universal_baseline(),TrialConfig(episodes=1))['gradient_steps']==32
