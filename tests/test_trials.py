import copy
from dataclasses import replace
import json

import pytest
import torch

from weight_space_env.meta import MetaConfig, create_episode
from weight_space_env.meta.interactive import Response, clipped_loss, relative_advantages, token_logps
from weight_space_env.meta.selection import BalancedSelector
from weight_space_env.meta.trials import TrialConfig, run_trial
from weight_space_env.meta.trial_evaluation import baseline, compare, run


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def config():
    return MetaConfig(families=("affine",),support_size=4,pool_size=3,feedback_size=7,query_size=19,
                      hidden=4,action_budget=2,gradient_budget=4)


def test_memory_is_causal_task_scoped_and_query_is_deferred():
    prototype=create_episode(config(),7)
    calls=[]
    original=prototype.task.metrics
    def metrics(predictions,labels):
        if len(labels)==19:
            assert len(calls)==4  # both attempts already completed
        return original(predictions,labels)
    prototype.task.metrics=metrics
    def policy(obs):
        calls.append(copy.deepcopy(obs))
        assert "query" not in obs and "final_query" not in obs
        return {"action":{"op":"train","steps":2,"optimizer":"adam","lr":0.03},
                "memory":f"remember step {len(calls)}"}
    result=run_trial(prototype,policy,TrialConfig(episodes=2,memory_chars=32))
    assert calls[0]["trial"]["memory"]==""
    assert calls[2]["trial"]["memory"]=="remember step 2"
    assert calls[0]["model"]["weights"]==calls[2]["model"]["weights"]
    assert result["weighted_query_gain"]==result["episodes"][-1]["query_gain"]
    assert result["meta_return"]==pytest.approx(result["weighted_query_gain"]-sum(r["cost"] for r in result["episodes"]))
    assert result["gradient_steps"]==8 and prototype.actions_used==0
    fresh=[]
    run_trial(create_episode(config(),8),lambda obs:(fresh.append(obs["trial"]["memory"]) or
        {"action":{"op":"stop"},"memory":"new task"}),TrialConfig(episodes=1))
    assert fresh==[""]


def test_memory_ablation_and_invalid_memory_do_not_gain_free_actions():
    seen=[]
    def policy(obs):
        seen.append(obs["trial"]["memory"])
        return {"action":{"op":"stop"},"memory":"generated memory"}
    result=run_trial(create_episode(config()),policy,TrialConfig(episodes=2,memory_mode="none"))
    assert seen==["",""] and result["final_memory"]==""
    result=run_trial(create_episode(config()),lambda obs:{"action":{"op":"stop"},"memory":"x"*100},
                     TrialConfig(episodes=1,memory_chars=4))
    assert result["invalid_actions"]==2 and result["actions_used"]==2 and result["final_memory"]==""


def test_auc_and_uniform_objective():
    result=run_trial(create_episode(config(),7),baseline("adam"),TrialConfig(episodes=2,objective="uniform"))
    a,b=result["episodes"]
    assert result["weighted_query_auc"]==pytest.approx((a["final_query"]["score"]+2*b["final_query"]["score"])/3)
    assert result["weighted_query_gain"]==pytest.approx((a["query_gain"]+b["query_gain"])/2)


def test_group_centering_and_asymmetric_clipping():
    torch.testing.assert_close(relative_advantages([1.,3.]),torch.tensor([-1.,1.]))
    assert not relative_advantages([2.,2.]).any()
    current=torch.tensor([0.,0.],requires_grad=True)
    loss=clipped_loss(current,torch.zeros(2),1.)
    loss.backward()
    torch.testing.assert_close(current.grad,torch.tensor([-0.5,-0.5]))
    above=torch.tensor([0.5],requires_grad=True)
    clipped_loss(above,torch.zeros(1),1.,0.2,0.28).backward()
    assert above.grad.item()==0
    with pytest.raises(ValueError):
        relative_advantages([1.])
    cispo=torch.tensor([0.5],requires_grad=True)
    clipped_loss(cispo,torch.zeros(1),1.,objective="cispo",importance_cap=1.2).backward()
    assert cispo.grad.item()==pytest.approx(-1.2)


@pytest.mark.parametrize("temperature",[1.,1.35])
def test_only_response_tokens_have_log_probability_targets(temperature):
    transformers=pytest.importorskip("transformers")
    model=transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=16,n_positions=32,
        n_embd=16,n_layer=1,n_head=2,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.))
    model.eval()
    response=Response({"input_ids":torch.tensor([[1,2,3]]),"attention_mask":torch.ones(1,3,dtype=torch.long)},
                      torch.tensor([4,5]),torch.zeros(2),temperature)
    actual=token_logps(model,response,"cpu")
    expected=model(input_ids=torch.tensor([[1,2,3,4,5]]),use_cache=False).logits[0,2:4].div(temperature).log_softmax(-1)
    expected=expected.gather(-1,torch.tensor([[4],[5]])).squeeze(-1)
    assert actual.shape==(2,)
    torch.testing.assert_close(actual,expected)


def test_multimodal_response_replay_keeps_image_inputs_and_positions():
    transformers=pytest.importorskip("transformers")
    if not hasattr(transformers,"Qwen3_5ForConditionalGeneration"):
        pytest.skip("Requires llm extra")
    cfg=transformers.Qwen3_5Config(text_config=dict(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
        linear_key_head_dim=16,linear_value_head_dim=16,linear_num_key_heads=1,linear_num_value_heads=2,
        layer_types=["linear_attention","full_attention"],rope_parameters={"rope_type":"default",
        "rope_theta":10000.,"partial_rotary_factor":0.5,"mrope_section":[1,1,2]}),
        vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,
            out_hidden_size=32,num_position_embeddings=16),
        image_token_id=60,video_token_id=61,vision_start_token_id=62,vision_end_token_id=63)
    model=transformers.Qwen3_5ForConditionalGeneration(cfg).eval()
    pixels=torch.randn(4,3*2*16*16)
    response=Response({"input_ids":torch.tensor([[62,60,63,4,5]]),"attention_mask":torch.ones(1,5,dtype=torch.long),
        "pixel_values":pixels,"image_grid_thw":torch.tensor([[1,2,2]])},torch.tensor([6,7]),torch.zeros(2))
    actual=token_logps(model,response,"cpu")
    expected=model(input_ids=torch.tensor([[62,60,63,4,5,6,7]]),attention_mask=torch.ones(1,7,dtype=torch.long),
        pixel_values=pixels,image_grid_thw=torch.tensor([[1,2,2]]),use_cache=False).logits[0,4:6].log_softmax(-1)
    expected=expected.gather(-1,torch.tensor([[6],[7]])).squeeze(-1)
    torch.testing.assert_close(actual,expected)


def validation_row(case="a",task="affine",score=0.4,split="validation",digest="same"):
    return {"case_id":case,"task":task,"split":split,"scenario_digest":digest,
            "protocol":"cross-episode-meta-eval-v1","budget_caps":{"actions":4},
            "trial_episodes":2,"weighted_query_auc":score}


def test_balanced_selection_shared_history_and_test_split_guard():
    selector=BalancedSelector()
    a,b=validation_row(),validation_row(score=0.6)
    result=selector.compare([a],[b])
    assert result["balanced_improvement_score"]==pytest.approx(4.) and result["accept_candidate"]
    assert len(selector.history)==1
    # A different dataset with the same case ID gets its own history namespace.
    selector.compare([validation_row(digest="new")],[validation_row(digest="new",score=0.5)])
    assert len(selector.history)==2
    before=copy.deepcopy(selector.history)
    with pytest.raises(ValueError,match="validation"):
        selector.compare([validation_row(split="test_id")],[validation_row(split="test_id",score=0.6)])
    assert selector.history==before


def test_trial_evaluation_and_budgets_match_for_ablations():
    cfg,options=config(),TrialConfig(episodes=2)
    a=run(cfg,options,lambda:baseline("noop"),cases=4)
    b=run(cfg,replace(options,memory_mode="none"),lambda:baseline("adam"),cases=4)
    assert compare(a["records"],b["records"])["cases"]==4
    wrong=copy.deepcopy(b["records"])
    wrong[0]["trial_episodes"]=3
    with pytest.raises(ValueError):
        compare(a["records"],wrong)


def test_interactive_sft_never_reads_query():
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    rows=list(interactive_sft_rows(config(),TrialConfig(episodes=2,memory_chars=96),2))
    assert rows
    for row in rows:
        completion=json.loads(row["completion"][0]["content"])
        observation=json.loads(row["prompt"][-1]["content"])
        assert set(completion)=={"action","memory"}
        assert "query" not in observation and len(completion["memory"])<=96


def _scripted_setup(tmp_path,monkeypatch,objective="grpo",credit="trajectory"):
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from examples.interactive_fixture import ScriptedSampler
    import weight_space_env.meta.interactive_training as module
    monkeypatch.setattr(module,"LanguageSampler",ScriptedSampler)
    ScriptedSampler.counter=0
    backend=Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder=decoders.ByteLevel()
    backend.train_from_iterator([json.dumps(create_episode(config(),7).snapshot())],trainers.BpeTrainer(
        vocab_size=384,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["<pad>","<eos>","<unk>"]))
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token="<pad>",eos_token="<eos>",unk_token="<unk>")
    tokenizer.chat_template="{% for m in messages %}{{ m['content'] + '<eos>' }}{% endfor %}"
    base=tmp_path/"base"
    tokenizer.save_pretrained(base)
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer),n_positions=4096,n_embd=16,n_layer=1,n_head=2,
        pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id))
    model.save_pretrained(base)
    root=dict(model=str(base),multimodal_model=False,bf16=False,use_cpu=True,lora_rank=2,lora_alpha=4,
        credit_assignment=credit,tasks_per_update=2,curriculum={"enabled":True,"uniform_fraction":.3},
        target_modules="all-linear",num_generations=2,max_steps=1,learning_rate=1e-4,beta=0.01,policy_objective=objective,
        output_dir=str(tmp_path/"run"),meta_env=dict(families=["affine"],hidden=4,support_size=4,
            pool_size=3,feedback_size=7,query_size=19,action_budget=2,gradient_budget=4),
        trial=dict(episodes=2,memory_chars=128))
    return module,root,ScriptedSampler


@pytest.mark.parametrize("credit",["trajectory","attempt_return_to_go"])
@pytest.mark.parametrize("objective",["grpo","cispo"])
def test_interactive_optimizer_and_adapter_resume_with_scripted_rollouts(tmp_path, monkeypatch, objective, credit):
    """Fixture tests real LoRA gradients/checkpointing, not on-policy efficacy."""
    module,root,_=_scripted_setup(tmp_path,monkeypatch,objective,credit)
    result=module.train_interactive(root)
    assert result["optimizer_steps"]==1
    assert len(result["metrics"][0]["task_groups"][0]["credit_target_means"]) == (2 if credit=="attempt_return_to_go" else 1)
    if credit=="attempt_return_to_go":
        with pytest.raises(ValueError,match="credit_assignment"):
            module.train_interactive({**root,"credit_assignment":"trajectory"},resume=str(tmp_path/"run"))
    assert len(result["metrics"][0]["task_groups"]) == 2 and result["curriculum"]["count"] == 2
    assert any("lora_B" in n and p.abs().sum()>0 for n,p in result["model"].named_parameters())
    assert (tmp_path/"run"/"adapter_model.safetensors").exists()
    resumed=module.train_interactive({**root,"max_steps":2},resume=str(tmp_path/"run"))
    assert resumed["optimizer_steps"]==2
    assert resumed["curriculum"]["count"] == 4
    finalized=module.train_interactive({**root,"max_steps":2},resume=str(tmp_path/"run"))
    assert finalized["optimizer_steps"] == 2 and finalized["metrics"] == []


@pytest.mark.parametrize('objective',['uniform','late','last'])
def test_return_to_go_excludes_earlier_costs_and_preserves_total(objective):
    opts=TrialConfig(episodes=3,objective=objective,cost_weight=2.)
    def policy(obs):
        action={'op':'train','lr':.01,'steps':1} if obs['trial']['attempt']==1 else {'op':'stop'}
        return {'action':action,'memory':'note'}
    row=run_trial(create_episode(config(),13),policy,opts)
    assert row['return_to_go'][0]==pytest.approx(row['meta_return'])
    assert row['return_to_go'][1]==pytest.approx(-4*config().action_cost)
    assert row['return_to_go'][2]==pytest.approx(-2*config().action_cost)
    assert sum(row['reward_by_attempt'])==pytest.approx(row['meta_return'])


def test_no_handoff_preserves_working_memory_and_isolates_attempts(tmp_path):
    from weight_space_env.meta.ablations import run_suite
    calls=[]
    def factory():
        seen=[]
        calls.append(seen)
        def policy(obs):
            seen.append(obs['trial']['memory'])
            return {'action':{'op':'train','lr':.01,'steps':1},'memory':str(len(seen))}
        return policy
    report=run_suite(config(),TrialConfig(episodes=2),factory,tmp_path,
                     cases=1,selected=['no_handoff'])
    assert calls==[['','1','2','3'],['','1','','3']]
    assert report['comparisons']['no_handoff']['micro']['meta_return']['mean_paired_difference']==0


def test_sft_no_handoff():
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    rows=list(interactive_sft_rows(config(),TrialConfig(episodes=2,memory_mode='within_attempt'),1))
    seen={}
    for row in rows:
        trial=json.loads(row['prompt'][-1]['content'])['trial']
        seen.setdefault(trial['attempt'],trial['memory'])
    assert seen=={1:'',2:''}


def test_handoff_report_locates_effect_only_after_boundary(tmp_path):
    from weight_space_env.meta.ablations import run_suite
    def policy(obs):
        train = obs['trial']['memory']=='ready'
        return {'action':{'op':'train','lr':.01,'steps':1} if train else {'op':'stop'},
                'memory':'ready' if not train else ''}
    report=run_suite(config(),TrialConfig(episodes=2),lambda:policy,tmp_path,
                     cases=3,splits=('test_id','test_ood'),selected=['no_handoff'])
    groups=report['comparisons']['no_handoff']['handoff_by_split']
    assert set(groups)=={'test_id','test_ood'}
    for group in groups.values():
        assert group['first_attempt_reply_mismatches']==0
        first,second=group['attempts']
        assert first['cost']==first['query_score']==0
        assert second['cost']>0
        assert second['reward']==pytest.approx(second['utility']-second['cost'])


def test_dynamic_group_budget_resume_and_temperature(tmp_path,monkeypatch):
    module,root,sampler=_scripted_setup(tmp_path,monkeypatch)
    class FirstGroupFlat(sampler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if sampler.counter<=2:
                self.good=False
    monkeypatch.setattr(module,"LanguageSampler",FirstGroupFlat)
    root.update(max_extra_groups=2,retry_temperature=1.35,seed_start=17,require_quality_spread=True)
    result=module.train_interactive(root)
    row=result["metrics"][0]
    assert row["optimizer_steps"]==1 and row["accepted_groups"]==2
    assert row["sampled_groups"]==3 and row["group_shortfall"]==0 and row["extra_groups"]==1
    assert [g["seed"] for g in row["task_groups"]]==[17,18,19]
    assert [g["temperature"] for g in row["task_groups"]]==[1.,1.,1.35]
    assert row["task_groups"][0]["skip_reason"]=="zero_advantage"
    assert result["curriculum"]["count"]==3
    with pytest.raises(ValueError,match="retry_temperature"):
        module.train_interactive({**root,"retry_temperature":1.5},resume=root["output_dir"])
    resumed=module.train_interactive({**root,"max_steps":2},resume=root["output_dir"])
    assert [g["seed"] for g in resumed["metrics"][0]["task_groups"]]==[20,21]
    assert resumed["optimizer_steps"]==2


def test_dynamic_groups_stop_at_cap_with_cost_only_signal(tmp_path,monkeypatch):
    module,root,_=_scripted_setup(tmp_path,monkeypatch)
    run=module.run_trial
    def equal_quality(*args,**kwargs):
        result=run(*args,**kwargs)
        result["weighted_utility_gain"]=0.
        result["meta_return"]=-result["cost"]
        return result
    monkeypatch.setattr(module,"run_trial",equal_quality)
    root.update(max_extra_groups=1,require_quality_spread=True)
    result=module.train_interactive(root)
    row=result["metrics"][0]
    assert row["skipped_update"] and row["sampled_groups"]==3 and row["group_shortfall"]==2
    assert result["optimizer_steps"]==0 and row["model_calls"]>=12
    assert all(g["skip_reason"]=="no_quality_spread" for g in row["task_groups"])
    for args in ({"max_extra_groups":-1},{"retry_temperature":0},{"temperature":float("nan")}):
        with pytest.raises(ValueError):
            module.train_interactive({**root,**args})


def test_flat_rewards_no_float32_rounding_advantage():
    for n in (3,7,10):
        assert not relative_advantages([.1234567]*n,True).any()


def test_scale_menu_sampling_replay_and_gradients():
    from weight_space_env.meta.interactive import LanguageSampler,scale_menu,menu_prefix
    transformers=pytest.importorskip("transformers")
    model=transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=128,n_positions=128,
        n_embd=16,n_layer=1,n_head=2,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)).eval()
    class CharTokenizer:
        def encode(self,text,**kwargs):
            return list(text.encode('ascii'))
        def apply_chat_template(self,*args,**kwargs):
            return {"input_ids":torch.tensor([[2,3,4]])}
    sampler=LanguageSampler(model,CharTokenizer(),{"scale_menu":True,"temperature":4.},"cpu")
    obs={"kind":"adaptive_optimizer_search","actions":{"allowed":["propose"],"probe_rate":1600},
         "candidates":[{"method":"adamw","rate":200,"id":0}]}
    for i in range(3):
        if i==2:
            obs["actions"]={"allowed":["commit"]}
        choices=scale_menu(obs)
        assert len(choices)==[3,2,3][i]
        reply=json.loads(sampler(obs))
        assert reply["action"] in choices and reply["memory"]==""
        response=sampler.responses[-1]
        logps=token_logps(model,response,"cpu")
        torch.testing.assert_close(logps,response.old_logps)
        logits=model(**response.prompt,use_cache=False).logits[0,-1,list(response.choices)]
        expected=(logits/4).log_softmax(0)[response.choices.index(response.completion.item())]
        torch.testing.assert_close(logps[0],expected)
        (-logps.sum()).backward()
        assert model.lm_head.weight.grad.abs().sum()>0
        if i<2:
            obs["candidates"].append({**reply["action"],"id":i+1})
    assert sampler.usage["completion_tokens"]==3
    with pytest.raises(ValueError,match="unique tokens"):
        menu_prefix({"input_ids":torch.tensor([[2]])},CharTokenizer(),[{"rate":i} for i in (10,11,20)])
