import json
from pathlib import Path

import pytest
import torch

from weight_space_env.meta import MetaConfig, create_episode
from weight_space_env.meta.optimizer_rules import DEFAULT_RULE, transform
from weight_space_env.meta.interactive_training import interactive_sft_rows
from weight_space_env.meta.trials import TrialConfig


def episode():
    return create_episode(MetaConfig(backend_options={"optimizer_rules":True},action_budget=12),7,"affine")


def test_bias_correction_survives_beta_changes_and_freezing():
    state={}
    def step(g,beta,mask):
        return transform(torch.tensor(g),[{"op":"momentum","beta":beta}],state,torch.tensor(mask))
    torch.testing.assert_close(step([2.,4.],.5,[True,True]),torch.tensor([2.,4.]))
    torch.testing.assert_close(step([0.,2.],.25,[False,True]),torch.tensor([0.,2/.875]))
    torch.testing.assert_close(step([4.,0.],.5,[True,False]),torch.tensor([2.5/.75,0.]))


def test_rule_matches_adam_and_preserves_frozen_weights():
    e=episode()
    adam=e.clone()
    rule=[{"op":"clip","norm":1.},{"op":"momentum","beta":.9},{"op":"rms","beta":.999,"source":"gradient"}]
    action={"op":"train","steps":4,"optimizer":"rule","rule":rule}
    assert e.step(action)["valid"]
    adam.step({"op":"train","steps":4,"optimizer":"adam"})
    torch.testing.assert_close(e.learner.weights,adam.learner.weights,atol=2e-6,rtol=1e-5)
    before=e.clone()
    assert e.step({**action,"scope":"head","rule":DEFAULT_RULE})["valid"]
    end=e.learner.layout[-2]["start"]
    assert torch.equal(e.learner.weights[:end],before.learner.weights[:end])
    assert not torch.equal(e.learner.weights[end:],before.learner.weights[end:])
    assert e.snapshot()["diagnostics"]["last_update_norm"]>0
    e.step({"op":"reset"})
    assert not e.learner.rule_state and not e.learner.diagnostics
    assert e.gradient_steps==8 and before.learner.rule_state


def test_invalid_rules_are_rejected_before_compute():
    e=episode()
    for rule in ([],[{"op":"sign"}]*2,[{"op":"rms","beta":True}],
                 [{"op":"clip","norm":float("inf")}],[{"op":"unknown"}],[{"op":"sign","extra":3}]):
        assert not e.step({"op":"train","optimizer":"rule","rule":rule})["valid"]
    assert e.gradient_steps==0 and e.invalid_actions==6 and not e.learner.rule_state
    assert not create_episode(MetaConfig(),7).step({"op":"train","optimizer":"rule","rule":DEFAULT_RULE})["valid"]


def test_optimizer_sft_uses_public_rule_contract():
    cfg=json.loads(Path('configs/qwen35_4b_optimizer_rules_lora_2x3090.json').read_text())
    rows=list(interactive_sft_rows(MetaConfig(**cfg['meta_env']),TrialConfig(episodes=1),4))
    assert rows
    for row in rows:
        obs=json.loads(row['prompt'][-1]['content'])
        assert 'optimizer_rule' in obs['actions'] and 'query' not in obs


def test_mutations_are_reproducible_and_distinct_under_stagnation():
    from weight_space_env.meta.rule_search import recipes
    from weight_space_env.meta.rule_evolution import offspring
    from weight_space_env.meta.optimizer_rules import validate_rule
    candidates=list(recipes(.0002))
    for generation in range(1,32):
        children=offspring(candidates,[0,1,2],6,generation)
        assert children==offspring(candidates,[0,1,2],6,generation)
        for parent,edit,recipe in children:
            validate_rule(recipe['rule'])
            assert recipe not in candidates
            candidates.append(recipe)
