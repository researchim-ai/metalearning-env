from dataclasses import replace
import copy
import json

import pytest

from weight_space_env.meta import MetaConfig
from weight_space_env.meta.scorecard import scorecard, paired_scorecard
from weight_space_env.meta.trial_evaluation import run, baseline, write_run
from weight_space_env.meta.trials import TrialConfig


def test_macro_balances_cells_then_families_and_separates_splits():
    rows = [dict(case_id=str(i), split='test_id', task='a', cell='easy', last_query_score=1.)
            for i in range(9)]
    rows += [dict(case_id='hard', split='test_id', task='a', cell='hard', last_query_score=0.),
             dict(case_id='b', split='test_id', task='b', cell='b', last_query_score=0., last_query_exact_match=0.),
             dict(case_id='ood', split='test_ood', task='a', cell='easy', last_query_score=.2)]
    result = scorecard(rows, ('a','b','c'), ('easy','hard','b'))
    metric = result['test_id']['metrics']['last_query_score']
    assert metric['macro_mean'] == .25
    assert metric['family_means'] == {'a':.5, 'b':0.}
    assert metric['cases'] == 11
    assert result['test_id']['missing_families'] == ['c']
    assert not result['test_id']['coverage_complete']
    assert result['test_ood']['missing_cells'] == ['b','hard']
    assert result['test_id']['metrics']['last_query_exact_match']['cases'] == 1
    assert result['test_id']['metrics']['last_query_exact_match']['missing_families'] == ['a', 'c']
    assert result['test_id']['metrics']['last_query_exact_match']['missing_cells'] == ['easy', 'hard']
    assert result['test_ood']['metrics']['last_query_score']['macro_mean'] == .2


def test_scorecard_rejects_duplicates_and_nonfinite():
    row = dict(case_id='a',split='test_id',task='a',last_query_score=1.)
    with pytest.raises(ValueError, match='unique'):
        scorecard([row,row])
    with pytest.raises(ValueError, match='Nonfinite'):
        scorecard([{**row,'last_query_score':float('nan')}])


def test_written_scorecard_and_matched_ablations(tmp_path):
    cfg = MetaConfig(families=('affine','sinusoid'), hidden=4, action_budget=1, query_size=8)
    options = TrialConfig(episodes=2)
    a = run(cfg, options, lambda:baseline('noop'), cases=2)
    b = run(cfg, replace(options,memory_mode='none'), lambda:baseline('noop'), cases=2)
    result = paired_scorecard(a['records'], b['records'])
    assert result['by_split']['test_id']['metrics']['last_query_score']['macro_mean'] == 0.
    write_run(a,tmp_path)
    assert json.loads((tmp_path/'scorecard.json').read_text())['test_id']['coverage_complete']
    wrong = copy.deepcopy(b['records'])
    wrong[0]['task'] = 'fake'
    with pytest.raises(ValueError,match='grouping'):
        paired_scorecard(a['records'],wrong)
    wrong = copy.deepcopy(b['records'])
    wrong[0]['budget_caps']['actions'] += 1
    with pytest.raises(ValueError,match='resource caps'):
        paired_scorecard(a['records'],wrong)


def test_bootstrap_is_balanced_reproducible_and_preserves_global_rng():
    import numpy as np
    rows = [dict(case_id=f'a{i}', split='test_id', task='a', cell='easy', last_query_score=1.)
            for i in range(20)]
    rows += [dict(case_id=f'b{i}', split='test_id', task='b', cell='hard', last_query_score=0.)
             for i in range(2)]
    np.random.seed(19)
    state = np.random.get_state()
    result = scorecard(rows)
    assert np.array_equal(state[1], np.random.get_state()[1])
    assert result == scorecard(list(reversed(rows)))
    metric = result['test_id']['metrics']['last_query_score']
    assert metric['macro_mean'] == .5
    assert metric['uncertainty']['ci95'] == [.5, .5]
    assert metric['uncertainty']['status'] == 'ok'
    assert metric['uncertainty']['min_cases_per_cell'] == 2
    rows[-1]['last_query_score'] = 1.
    interval = scorecard(rows)['test_id']['metrics']['last_query_score']['uncertainty']['ci95']
    assert interval == [.5, 1.]


def test_singleton_stratum_suppresses_uncertainty_and_validates_options():
    rows = [dict(case_id=str(i), split='test_id', task='a', cell=str(i), last_query_score=float(i))
            for i in range(2)]
    uncertainty = scorecard(rows)['test_id']['metrics']['last_query_score']['uncertainty']
    assert uncertainty['status'] == 'insufficient_cases'
    assert uncertainty['ci95'] is None
    for samples in (0, 99, True, 100.5):
        with pytest.raises(ValueError, match='bootstrap_samples'):
            scorecard(rows, bootstrap_samples=samples)
    with pytest.raises(ValueError, match='bootstrap_seed'):
        scorecard(rows, bootstrap_seed=-1)


def test_bootstrap_uses_paired_deltas_and_reports_signed_fractions():
    cfg = MetaConfig(families=('affine',), hidden=4, action_budget=1, query_size=8)
    records = run(cfg, TrialConfig(episodes=1), lambda:baseline('noop'), cases=4)['records']
    candidate = copy.deepcopy(records)
    # An identical policy must have exactly zero paired uncertainty, even when
    # its absolute scores vary greatly between tasks.
    stats = paired_scorecard(records, candidate)['by_split']['test_id']['metrics']['last_query_score']
    assert stats['uncertainty']['ci95'] == [0., 0.]
    assert stats['paired_case_fractions'] == {'positive':0., 'zero':1., 'negative':0.}
    for row, delta in zip(candidate, (-.1, 0., .1, .2)):
        row['last_query_score'] += delta
    stats = paired_scorecard(records, candidate)['by_split']['test_id']['metrics']['last_query_score']
    assert stats['paired_case_fractions'] == {'positive':.5, 'zero':.25, 'negative':.25}
    assert stats['uncertainty']['ci95'][0] < stats['macro_mean'] < stats['uncertainty']['ci95'][1]


def test_matched_profile_cells_do_not_inflate_bootstrap_sample_size():
    rows = [dict(case_id=f'base:{i}', seed=i, task='a', cell='low', split='test_id', last_query_score=float(i))
            for i in range(4)]
    base = scorecard(rows)['test_id']['metrics']['last_query_score']['uncertainty']['ci95']
    copies = [{**r, 'case_id':r['case_id']+':high', 'cell':'high'} for r in rows]
    paired = scorecard(rows+copies)['test_id']['metrics']['last_query_score']['uncertainty']['ci95']
    assert paired == base
