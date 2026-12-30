"""Real offline causal-LM LoRA updates, isolation, budgets, and causal evaluation."""
import copy
from dataclasses import asdict,replace
import json

import pytest
import torch

from weight_space_env.meta.backends import create_episode
from weight_space_env.meta.config import MetaConfig
from weight_space_env.meta.llm_baselines import llm_baseline,llm_teacher_plan
from weight_space_env.meta.llm_tasks import sample_text_task
from weight_space_env.meta.student import clear_student_cache
from weight_space_env.meta.trials import TrialConfig,run_trial


@pytest.fixture(scope="module")
def student_config(tmp_path_factory):
    pytest.importorskip("transformers")
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    path = tmp_path_factory.mktemp("student")/"base"
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    corpus = ["Answer the question concisely. Output only the answer. What is code item_123? blue 123",
              "Request Transform abc Substitute each letter using Preserve order."]
    raw.train_from_iterator(corpus,trainers.BpeTrainer(vocab_size=320,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["<pad>","<eos>","<unk>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token="<pad>",eos_token="<eos>",unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"
    tok.save_pretrained(path)
    with torch.random.fork_rng():
        torch.manual_seed(5)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_positions=1024,n_embd=24,n_layer=1,n_head=2,
            resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id))
    model.save_pretrained(path)
    cfg = MetaConfig(backend="llm_student",families=("knowledge","rewrite"),support_size=2,pool_size=2,
        feedback_size=2,query_size=3,action_budget=6,gradient_budget=12,example_budget=128,label_budget=2,
        allowed_ops=("synthesize","select","train","label","context","reset","stop"),
        backend_options={"student":{"model":str(path),"device":"cpu","bf16":False,"rank":2,"alpha":4,
            "target_modules":"all-linear","max_length":1024,"context_tokens":768,"batch_size":1},
            "fact_count":3,"synthetic_budget":3,"training_token_budget":16384,"query_exact_match":False})
    yield cfg
    clear_student_cache()


def test_procedural_tasks_and_split_namespaces(student_config):
    cfg = student_config
    for family in cfg.families:
        a,b = sample_text_task(cfg,7,family),sample_text_task(cfg,7,family)
        assert asdict(a) == asdict(b)
        c = sample_text_task(replace(cfg,split="test_ood"),7,family)
        assert asdict(a) != asdict(c)
        prompts = [p["input"] for role in (a.support,a.pool,a.feedback,a.query) for p in role]
        assert len(set(prompts)) == len(prompts)


def test_external_tasks_strict_partitions(student_config,tmp_path):
    row = {"task_id":"unique-task","split":"train","family":"custom","description":"Facts","source":"a is blue",
        "support":[{"input":"a?","output":"blue"}],"pool":[],
        "feedback":[{"input":"a color?","output":"blue"}],"query":[{"input":"color of a?","output":"blue"}]}
    path = tmp_path/"tasks.jsonl"
    path.write_text(json.dumps(row)+"\n")
    cfg = replace(student_config,backend_options={**student_config.backend_options,"tasks_path":str(path)})
    assert sample_text_task(cfg,0,"custom").query == row["query"]
    with pytest.raises(ValueError,match="No external"):
        sample_text_task(replace(cfg,split="validation"),0,"custom")
    duplicate = {**row,"split":"validation"}
    path.write_text(json.dumps(row)+"\n"+json.dumps(duplicate)+"\n")
    with pytest.raises(ValueError,match="globally unique"):
        sample_text_task(cfg,0,"custom")
    row["query"] = row["support"]
    path.write_text(json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="disjoint"):
        sample_text_task(cfg,0,"custom")


def test_real_student_updates_answer_mask_and_clone_isolation(student_config):
    episode = create_episode(student_config,0,"knowledge")
    other = episode.clone()
    assert other.engine is episode.engine
    row = {"input":"What color?","output":"blue"}
    ids,labels,prefix = episode.engine.encode(row)
    assert all(x == -100 for x in labels[:prefix]) and labels[prefix:] == ids[prefix:]
    before = episode.engine.evaluate(episode.state,[row])["loss"]
    frozen = {n:p.detach().clone() for n,p in episode.engine.model.named_parameters() if not p.requires_grad}
    encoded = [episode.engine.encode(row)]
    episode.state = episode.engine.train(episode.state,encoded,10,0.01,"adamw",0.)
    after = episode.engine.evaluate(episode.state,[row])["loss"]
    assert after < before
    for name,p in episode.engine.model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(p,frozen[name],rtol=0,atol=0)
    assert any(not torch.equal(t,episode.state["adapter"][name]) for name,t in other.state["adapter"].items())
    assert episode.engine.evaluate(other.state,[row])["loss"] == pytest.approx(before,abs=1e-6)
    assert episode.state["optimizer"] is not None and other.state["optimizer"] is None
    # Switching to a clone and back must restore moments as well as weights.
    state = copy.deepcopy(episode.state)
    next_a = episode.engine.train(state,encoded,1,0.001,"adamw",0.)
    episode.engine.evaluate(other.state,[row])
    next_b = episode.engine.train(state,encoded,1,0.001,"adamw",0.)
    for name in next_a["adapter"]:
        torch.testing.assert_close(next_a["adapter"][name],next_b["adapter"][name])


def test_data_selection_labels_tokens_and_reset(student_config):
    episode = create_episode(student_config,4,"knowledge")
    original = copy.deepcopy(episode.state)
    row = {"input":"What color?","output":"blue"}
    assert episode.step({"op":"synthesize","examples":[row]})["valid"]
    assert episode.step({"op":"label","ids":[0]})["valid"]
    assert episode.step({"op":"select","ids":[2]})["valid"]
    expected = len(episode.engine.encode(row)[0])*2
    assert episode.step({"op":"train","steps":2,"lr":0.001})["valid"]
    assert episode.gradient_examples == 2 and episode.training_tokens == expected
    assert episode.state["optimizer"] is not None
    spent = episode.total_cost
    assert episode.step({"op":"reset"})["valid"]
    assert episode.total_cost > spent and episode.gradient_steps == 2 and episode.synthetic_examples == 1
    assert len(episode.dataset) == 4 and episode.state["optimizer"] is None
    for key in original["adapter"]:
        torch.testing.assert_close(original["adapter"][key],episode.state["adapter"][key])


def test_invalid_actions_atomic_and_failed_compute_not_refunded(student_config,monkeypatch):
    episode = create_episode(student_config,5,"knowledge")
    before = copy.deepcopy(episode.dataset)
    assert not episode.step({"op":"synthesize","examples":[{"input":"valid?","output":"yes"},{"input":"bad"}]})["valid"]
    assert episode.dataset == before and episode.synthetic_examples == 0
    assert not episode.step({"op":"train","steps":True})["valid"]
    state = copy.deepcopy(episode.state)
    def fail(*args,**kwargs):
        raise FloatingPointError("fixture failure")
    monkeypatch.setattr(episode.engine,"train",fail)
    assert not episode.step({"op":"train","steps":1,"lr":0.001})["valid"]
    assert episode.gradient_steps == 1 and episode.training_tokens > 0
    for key in state["adapter"]:
        torch.testing.assert_close(state["adapter"][key],episode.state["adapter"][key])


def test_hidden_query_deferred_across_trials_and_public_snapshot(student_config,monkeypatch):
    prototype = create_episode(student_config,8,"knowledge")
    engine,measurements,actions = prototype.engine,[],[]
    evaluate = engine.evaluate
    def record(state,rows,*args,**kwargs):
        if rows == prototype.task.query:
            measurements.append(len(actions))
        return evaluate(state,rows,*args,**kwargs)
    monkeypatch.setattr(engine,"evaluate",record)
    def policy(obs):
        assert "query" not in obs and "feedback_examples" not in obs
        assert all("output" not in row for row in obs["unlabeled_pool"])
        actions.append(obs["trial"]["attempt"])
        return {"action":{"op":"stop"},"memory":"evidence"}
    result = run_trial(prototype,policy,TrialConfig(episodes=2))
    assert measurements == [2]*3  # shared initial query baseline is evaluated once
    assert result["backend_usage"]["training_tokens"] == 0
    assert result["meta_return"] == pytest.approx(-result["cost"])


def test_feedback_teacher_and_adapter_export(student_config,tmp_path,monkeypatch):
    episode = create_episode(student_config,10,"knowledge")
    # Teacher must never ask finish()/query to choose demonstrations.
    monkeypatch.setattr(type(episode),"finish",lambda *args:pytest.fail("teacher accessed query"))
    plan = llm_teacher_plan(episode)
    assert plan["plan"]
    branch = episode.clone()
    for action in plan["plan"]:
        assert branch.step(action)["valid"]
    branch.export(tmp_path/"export")
    assert (tmp_path/"export"/"adapter_model.safetensors").exists()
    metadata = json.loads((tmp_path/"export"/"adaptation.json").read_text())
    assert "context" in metadata and metadata["student_fingerprint"] == episode.engine.fingerprint
    from peft import load_peft_weights
    restored = {"adapter":load_peft_weights(tmp_path/"export",device="cpu"),"optimizer":None,"optimizer_kind":None}
    expected = branch.engine.evaluate(branch.state,branch.task.feedback,branch._context())
    actual = branch.engine.evaluate(restored,branch.task.feedback,metadata["context"])
    assert expected["score"] == pytest.approx(actual["score"],abs=1e-8)


def test_training_token_budget_and_context_limit(student_config):
    cfg = replace(student_config,backend_options={**student_config.backend_options,"training_token_budget":1})
    episode = create_episode(cfg,12,"knowledge")
    event = episode.step({"op":"train","steps":1})
    assert not event["valid"] and episode.gradient_steps == episode.training_tokens == 0
    assert episode.step({"op":"context","mode":"examples","ids":[0]})["valid"]
    assert episode.context_mode == "examples"
    assert not episode.step({"op":"context","mode":"source","ids":[0]})["valid"]


def test_single_controller_layout_guard(student_config,monkeypatch):
    from weight_space_env.meta.interactive_training import validate_student_layout
    monkeypatch.setenv("WORLD_SIZE","2")
    with pytest.raises(ValueError,match="one controller"):
        validate_student_layout({"meta_env":asdict(student_config),"use_cpu":True})


def test_student_loss_matches_full_logits_for_mixed_answer_lengths(student_config):
    episode = create_episode(student_config,14,"knowledge")
    engine = episode.engine
    rows = [engine.encode({"input":"short?","output":"yes"}),
            engine.encode({"input":"a longer question?","output":"longer answer"})]
    engine.activate(episode.state)
    engine.model.eval()
    with torch.no_grad():
        optimized = engine._losses(engine._batch(rows))
        engine.keep_logits = False
        try:
            complete = engine._losses(engine._batch(rows))
        finally:
            engine.keep_logits = True
    torch.testing.assert_close(optimized,complete)


def test_matched_student_baselines_and_backend_caps(student_config):
    from weight_space_env.meta.trial_evaluation import run,compare
    student_config = replace(student_config,backend_options={**student_config.backend_options,"query_exact_match":True})
    opts = TrialConfig(episodes=1)
    a = run(student_config,opts,lambda:llm_baseline("noop"),cases=2,splits=("validation",))
    b = run(student_config,opts,lambda:llm_baseline("fixed_lora",steps=1),cases=2,splits=("validation",))
    comparison = compare(a["records"],b["records"])
    assert comparison["cases"] == 2 and "last_query_exact_match" in comparison
    assert b["records"][0]["backend_usage"]["training_tokens"] > 0
    tampered = copy.deepcopy(b["records"])
    tampered[0]["backend_usage"]["training_tokens"] = 10**12
    with pytest.raises(ValueError,match="backend resources"):
        compare(a["records"],tampered)
    forbidden = replace(student_config,allowed_ops=("train","stop"))
    obs = create_episode(forbidden,0,"knowledge").snapshot()
    from weight_space_env.meta.trials import trial_observation
    with pytest.raises(ValueError,match="context capability"):
        llm_baseline("fewshot")(trial_observation(create_episode(forbidden,0,"knowledge"),opts,0,""))


def test_diagnostics_frozen_feedback_and_relative_reward(student_config):
    prototype = create_episode(student_config,31,"knowledge")
    seen = []
    def policy(obs):
        seen.append(copy.deepcopy(obs))
        if len(seen) % 3 != 0:
            return {"action":{"op":"train","steps":1,"lr":.001},"memory":""}
        return {"action":{"op":"stop"},"memory":""}
    options = TrialConfig(episodes=1,feedback_mode="frozen",memory_mode="summary",reward_mode="relative_loss")
    report = run_trial(prototype,policy,options)
    for obs in seen:
        assert obs["feedback"] == prototype.initial_feedback
        assert "feedback_score_delta" not in obs["diagnostics"] and "generalization_gap" not in obs["diagnostics"]
        assert all(row["feedback"] == prototype.initial_feedback for row in obs["recent_history"])
    assert seen[1]["diagnostics"]["gradient_norm_before_clip"] > 0
    assert seen[1]["diagnostics"]["adapter_update_norm"] > 0
    assert report["backend_usage"]["diagnostic_tokens"] > 0
    assert report["meta_return"] == pytest.approx(report["weighted_utility_gain"]-report["cost"])
    assert json.loads(report["trajectory"][0]["memory"])["score"] == pytest.approx(prototype.initial_feedback["score"],abs=1e-4)


def test_pilot_selects_before_query_and_seeds_only_matching_train_curriculum(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.pilot import run_pilot,seed_curriculum
    from weight_space_env.meta.curriculum import TaskCurriculum
    cfg = replace(student_config,families=("knowledge",),gradient_budget=2,query_size=2,
                  allowed_ops=("synthesize","train","stop"))
    options = TrialConfig(reward_mode="relative_loss")
    report = run_pilot(cfg,options,cases=2,lrs=[.001],steps=1)
    assert report["fit_cases"] == report["holdout_cases"] == 1
    assert len(report["records"][0]["recipes"]) == 3
    path = tmp_path/"pilot.json"
    path.write_text(json.dumps(report))
    scheduler = TaskCurriculum(cfg,{"enabled":True})
    seed_curriculum(scheduler,path,report["student_fingerprint"],options)
    assert scheduler.stats["knowledge"]["visits"] == 2
    report["split"] = "test_id"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="train-only"):
        seed_curriculum(scheduler,path,report["student_fingerprint"],options)
    with pytest.raises(ValueError,match="split=train"):
        run_pilot(replace(cfg,split="validation"),options,cases=2,lrs=[.001])


def test_recovery_sft_cache_and_weights_only_teacher(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.interactive_training import cached_sft_rows,student_runtime_config
    cfg = replace(student_config,families=("knowledge",),gradient_budget=3,action_budget=4,
                  allowed_ops=("train","synthesize","stop"))
    root = student_runtime_config({"meta_env":asdict(cfg),"dataset_size":2,"sft_recovery_fraction":1.,
                                  "sft_cache":str(tmp_path/"rows.json"),"cpu_threads":1})
    options = TrialConfig(episodes=1,memory_chars=256)
    rows = cached_sft_rows(root,cfg,options)
    obs = json.loads(rows[0]["prompt"][-1]["content"])
    assert obs["recent_history"][0]["action"]["lr"] == .01
    assert obs["budgets"]["gradient_steps_remaining"] == 2
    # A valid cache must not run inner teachers again.
    import weight_space_env.meta.teachers as teachers
    monkeypatch.setattr(teachers,"teacher_plan",lambda *args:pytest.fail("cache regenerated"))
    assert cached_sft_rows(root,cfg,options) == rows
    with pytest.raises(ValueError,match="cache configuration"):
        cached_sft_rows({**root,"dataset_size":3},cfg,options)


def test_full_recipe_with_tiny_models_and_validation_ablations(student_config,tmp_path):
    from examples.smoke_student import tiny_base
    from weight_space_env.meta.recipe import run_recipe
    controller = tmp_path/"controller"
    controller.mkdir()
    tiny_base(controller)
    cfg = replace(student_config,families=("knowledge",),gradient_budget=2,action_budget=3,query_size=2,
                  allowed_ops=("synthesize","train","stop"),
                  backend_options={**student_config.backend_options,"support_noise":.5,"retention_size":1})
    root = dict(environment="meta",algorithm="interactive_grpo",model=str(controller),use_cpu=True,bf16=False,
        lora_rank=2,lora_alpha=4,target_modules="all-linear",num_generations=2,tasks_per_update=2,
        dataset_size=1,per_device_batch_size=1,gradient_accumulation_steps=1,max_prompt_tokens=6144,
        max_completion_length=32,save_steps=1,cpu_threads=1,meta_env=asdict(cfg),
        trial=dict(episodes=1,memory_chars=96,reward_mode="relative_loss",retention_weight=.2),
        curriculum=dict(enabled=True,uniform_fraction=.3))
    # SFT labels need more room than the intentionally tiny stochastic rollout.
    root["max_completion_length"] = 512
    # An untrained tiny LM need not solve tasks: this tests the complete orchestration.
    result = run_recipe(root,tmp_path/"recipe",pilot_cases=2,sft_steps=1,rl_steps=1,validation_cases=1,force=True)
    assert result["status"] == "complete"
    assert result["comparisons"]["grpo_minus_sft"]["cases"] == 1
    assert "weighted_retention_penalty" in result["comparisons"]["grpo_minus_sft"]
    assert (tmp_path/"recipe"/"validation"/"grpo"/"frozen_feedback"/"episodes.jsonl").exists()
    assert (tmp_path/"recipe"/"sft_examples.json").exists()
    with pytest.raises(ValueError,match="another configuration"):
        run_recipe({**root,"seed":123},tmp_path/"recipe",pilot_cases=2,sft_steps=1,rl_steps=1,validation_cases=1,force=True)


def test_retention_is_private_deferred_and_enters_terminal_reward(student_config,monkeypatch):
    cfg = replace(student_config,backend_options={**student_config.backend_options,"retention_size":2})
    prototype = create_episode(cfg,60,"knowledge")
    calls,probes = [],[]
    measure = prototype.engine.evaluate
    def evaluate(state,rows,*args,**kwargs):
        result = measure(state,rows,*args,**kwargs)
        if rows == prototype.task.retention:
            assert len(calls) == 4
            probes.append(1)
            if state["optimizer"] is not None:
                # Deterministic degradation fixture; real task updates still run.
                result["content_loss"] += 1.
        return result
    monkeypatch.setattr(prototype.engine,"evaluate",evaluate)
    def policy(obs):
        calls.append(obs)
        assert "retention" not in obs
        for anchor in prototype.task.retention:
            assert anchor["input"] not in json.dumps(obs)
        action = {"op":"train","steps":1,"lr":.001} if len(calls)%2 else {"op":"stop"}
        return {"action":action,"memory":""}
    report = run_trial(prototype,policy,TrialConfig(episodes=2,reward_mode="relative_loss",retention_weight=.5,retention_tolerance=0.))
    assert len(probes) == 3  # one shared baseline and two final evaluations
    assert report["weighted_retention_penalty"] > 0 and report["backend_usage"]["retention_tokens"] > 0
    assert report["meta_return"] == pytest.approx(report["weighted_utility_gain"]-report["cost"]-report["weighted_retention_penalty"])


@pytest.mark.parametrize("family",["knowledge","classification","extraction","rewrite"])
def test_public_curation_filters_bad_support_then_uses_clean_labels(student_config,family):
    from weight_space_env.meta.curation import verified_ids
    cfg = replace(student_config,backend_options={**student_config.backend_options,"support_noise":1.})
    episode = create_episode(cfg,61,family)
    assert verified_ids(episode.snapshot()) == []
    result = run_trial(episode,llm_baseline("curated_lora",steps=1),TrialConfig(episodes=1))
    ops = [r["reply"]["action"]["op"] for r in result["trajectory"]]
    assert ops[:2] == ["label","select"]
    selected = result["trajectory"][1]["reply"]["action"]["ids"]
    assert selected == [2,3]
    assert result["invalid_actions"] == 0 and result["gradient_steps"] > 0


def test_pilot_fit_holdout_is_balanced_within_noise_cells(student_config):
    from weight_space_env.meta.pilot import run_pilot
    cfg = replace(student_config,families=("knowledge",),gradient_budget=1,query_size=2,
                  allowed_ops=("train","stop"))
    settings = {"cells":[{"name":"clean","family":"knowledge","backend_options":{"support_noise":0.}},
                         {"name":"noisy","family":"knowledge","backend_options":{"support_noise":.5}}]}
    with pytest.raises(ValueError,match="at least 4"):
        run_pilot(cfg,TrialConfig(),cases=2,lrs=[.001],curriculum=settings)
    report = run_pilot(cfg,TrialConfig(),cases=4,lrs=[.001],curriculum=settings)
    for cell in ("clean","noisy"):
        assert {r["pilot_partition"] for r in report["records"] if r["cell"] == cell} == {"fit","holdout"}


def test_retention_reward_comparison_and_missing_probes_fail_early(student_config):
    from weight_space_env.meta.trial_evaluation import run,compare
    options = TrialConfig(episodes=1,retention_weight=.5)
    prototype = create_episode(student_config,63,"knowledge")
    with pytest.raises(ValueError,match="probes"):
        run_trial(prototype,lambda obs:pytest.fail("policy called without probes"),options)
    cfg = replace(student_config,backend_options={**student_config.backend_options,"retention_size":1})
    a = run(cfg,options,lambda:llm_baseline("noop"),cases=1,splits=("validation",))
    b = run(cfg,options,lambda:llm_baseline("fixed_lora",steps=1),cases=1,splits=("validation",))
    assert "weighted_retention_penalty" in compare(a["records"],b["records"])
    b["records"][0]["weighted_retention_penalty"] += .1
    with pytest.raises(ValueError,match="accounting"):
        compare(a["records"],b["records"])


def test_mixture_llm_child_uses_real_student_and_its_own_reward_contract(student_config):
    from weight_space_env.meta.interactive_training import student_runtime_config
    child = {k:v for k,v in asdict(student_config).items() if k not in ("backend","families","split","seed")}
    child["backend_options"] = {**child["backend_options"],"retention_size":1,
        "trial_overrides":{"reward_mode":"relative_loss","retention_weight":.2}}
    cfg = MetaConfig(backend="mixture",families=("llm_student/knowledge",),gradient_budget=0,
        backend_options={"backends":{"llm_student":child}})
    episode = create_episode(cfg,71,"llm_student/knowledge")
    assert episode.engine is episode.clone().engine and episode.config.backend == "llm_student"
    result = run_trial(episode,llm_baseline("fixed_lora",steps=1),TrialConfig(episodes=1,feedback_mode="frozen"))
    assert result["gradient_steps"] > 0 and result["backend_usage"]["retention_tokens"] > 0
    assert result["trial_config"]["reward_mode"] == "relative_loss"
    assert result["trial_config"]["feedback_mode"] == "frozen"
    identity = student_runtime_config({"meta_env":asdict(cfg),"use_cpu":True})["student_runtime_identity"]
    assert identity["children"]["llm_student"]["student"] == episode.engine.fingerprint


def harness_config(student_config, **options):
    from weight_space_env.meta.harness import OPS
    return replace(student_config,backend='harness',allowed_ops=OPS,action_budget=8,
        gradient_budget=0,example_budget=0,label_budget=0,
        backend_options={**student_config.backend_options,'evaluation_budget':2,**options})


def test_harness_actual_student_frozen_and_clone_isolated(student_config):
    from weight_space_env.meta.harness import DEFAULT
    cfg=harness_config(student_config)
    e=create_episode(cfg,7,'knowledge')
    initial={k:v.clone() for k,v in e.state['adapter'].items()}
    branch=e.clone()
    assert branch.engine is e.engine
    recipe={**DEFAULT,'context_mode':'source','instruction':'Use only the supplied facts.'}
    assert branch.step({'op':'configure','recipe':recipe})['valid']
    assert e.recipe==DEFAULT
    assert branch.step({'op':'evaluate'})['valid']
    result=branch.finish()
    assert result['gradient_steps']==0 and result['backend_usage']['evaluations']==1
    assert result['backend_usage']['solver_calls']==len(e.task.feedback)
    assert all(torch.equal(initial[k],v) for k,v in branch.state['adapter'].items())
    assert result==branch.finish()
    assert result['cost']==pytest.approx(branch.total_cost+branch.call_cost)


def test_harness_revision_executes_generated_draft_without_labels(student_config,monkeypatch):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(harness_config(student_config),5,'rewrite')
    seen=[]
    generate=e.engine.generate_many
    evaluate=e.engine.evaluate
    def draft(state,questions,context=''):
        seen.append(('draft',questions))
        # Execute the actual tiny model, then use a known draft to test prompt wiring.
        generate(state,questions,context)
        return [{'answer':'DRAFT_SENTINEL','prompt_tokens':10,'completion_tokens':2} for _ in questions]
    def check(state,rows,context='',exact=False):
        assert all('DRAFT_SENTINEL' in row['input'] for row in rows)
        seen.append(('check',rows[0]['input']))
        return evaluate(state,rows,context,exact)
    monkeypatch.setattr(e.engine,'generate_many',draft)
    monkeypatch.setattr(e.engine,'evaluate',check)
    assert e.step({'op':'configure','recipe':{**DEFAULT,'strategy':'revise'}})['valid']
    assert e.step({'op':'evaluate'})['valid']
    assert [s[0] for s in seen]==['draft','check']
    assert len(seen[0][1])==len(e.task.feedback)
    assert e.solver_calls==2*len(e.task.feedback)


def test_harness_invalid_and_exhausted_evaluation_are_paid(student_config):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(harness_config(student_config,evaluation_budget=0),4,'knowledge')
    assert not e.step({'op':'evaluate'})['valid']
    assert not e.step({'op':'configure','recipe':{**DEFAULT,'ids':[True]}})['valid']
    assert not e.step({'op':'configure','recipe':{**DEFAULT,'instruction':'x'*513}})['valid']
    assert e.recipe==DEFAULT and e.invalid_actions==3 and e.evaluations==0
    assert e.total_cost==pytest.approx(3*(e.config.action_cost+e.config.invalid_cost))


def test_harness_queries_deferred_and_teacher_uses_feedback_only(student_config,monkeypatch):
    from weight_space_env.meta.harness import HarnessEpisode, harness_policy, teacher_plan
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=harness_config(student_config)
    e=create_episode(cfg,9,'knowledge')
    calls=[]
    original=HarnessEpisode._score
    def checked(self,rows,recipe,state=None):
        if rows is self.task.query:
            assert len(calls)==6 # configure/evaluate/stop for each attempt
        return original(self,rows,recipe,state)
    monkeypatch.setattr(HarnessEpisode,'_score',checked)
    def policy(obs):
        calls.append(obs)
        assert 'query' not in obs
        return harness_policy(obs)
    result=run_trial(e,policy,TrialConfig(episodes=2))
    assert result['gradient_steps']==0
    def no_query(self,rows,recipe,state=None):
        assert rows is not self.task.query
        return original(self,rows,recipe,state)
    monkeypatch.setattr(HarnessEpisode,'_score',no_query)
    assert teacher_plan(e)['plan']
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1),1))
    assert rows


def test_harness_layout_and_runtime_identity(student_config,monkeypatch):
    from weight_space_env.meta.interactive_training import validate_student_layout,student_runtime_config
    cfg=harness_config(student_config)
    root={'meta_env':asdict(cfg),'use_cpu':True}
    assert student_runtime_config(root)['student_runtime_identity']['harness_revision']
    monkeypatch.setenv('WORLD_SIZE','2')
    with pytest.raises(ValueError,match='one controller'):
        validate_student_layout(root)


def joint_config(student_config):
    cfg=harness_config(student_config,enable_training=True,training_token_budget=8192)
    return replace(cfg,allowed_ops=(*cfg.allowed_ops,'train'),gradient_budget=3,example_budget=32,action_budget=10)


def test_joint_harness_updates_weights_preserves_initial_baseline_and_reset(student_config):
    from weight_space_env.meta.harness import DEFAULT
    cfg=joint_config(student_config)
    prototype=create_episode(cfg,17,'knowledge')
    e=prototype.clone()
    initial={k:v.clone() for k,v in e.state['adapter'].items()}
    assert e.step({'op':'train','steps':1,'lr':.001})['valid']
    assert any(not torch.equal(v,initial[k]) for k,v in e.state['adapter'].items())
    assert e.feedback_state_version==0 and e.state_version==1
    assert e.step({'op':'evaluate'})['valid']
    assert e.feedback_state_version==1
    result=e.finish()
    pristine=prototype.finish()
    assert result['initial_query']==pristine['initial_query']
    assert result['gradient_steps']==1 and result['backend_usage']['training_tokens']>0
    fresh=create_episode(cfg,17,'knowledge')
    fresh.step({'op':'train','steps':1})
    fresh.step({'op':'reset'})
    assert fresh.gradient_steps==1 and fresh.recipe==DEFAULT
    assert all(torch.equal(v,initial[k]) for k,v in fresh.state['adapter'].items())


@pytest.mark.parametrize('mode,can_train,can_configure',[
    ('both',True,True),('harness_only',False,True),('weights_only',True,False),('neither',False,False)])
def test_joint_ablation_capabilities_and_matched_comparisons(student_config,mode,can_train,can_configure):
    from weight_space_env.meta.harness import DEFAULT
    from weight_space_env.meta.trial_evaluation import run,compare
    cfg=joint_config(student_config)
    ops=[]
    def policy(obs):
        ops.append(obs['actions']['allowed'])
        return {'action':{'op':'stop'},'memory':''}
    a=run(cfg,TrialConfig(episodes=1),lambda:policy,cases=1)
    b=run(cfg,TrialConfig(episodes=1,adaptation_mode=mode),lambda:policy,cases=1)
    assert ('train' in ops[-1])==can_train
    assert ('configure' in ops[-1])==can_configure
    compare(a['records'],b['records'])
    e=create_episode(cfg,1,'knowledge');e.adaptation_mode=mode
    assert e.step({'op':'configure','recipe':DEFAULT})['valid']==can_configure
    assert e.step({'op':'train','steps':1})['valid']==can_train


def test_joint_failed_training_reserves_work_without_committing_state(student_config,monkeypatch):
    e=create_episode(joint_config(student_config),3,'knowledge')
    initial={k:v.clone() for k,v in e.state['adapter'].items()}
    def fail(*args,**kwargs):
        raise FloatingPointError('failed update')
    monkeypatch.setattr(e.engine,'train',fail)
    assert not e.step({'op':'train','steps':1})['valid']
    assert e.gradient_steps==1 and e.training_tokens>0 and e.state_version==0
    assert all(torch.equal(v,initial[k]) for k,v in e.state['adapter'].items())


def test_joint_sft_has_actual_training_action_and_terminal_retention(student_config):
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=joint_config(student_config)
    cfg=replace(cfg,backend_options={**cfg.backend_options,'retention_size':2})
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1),1))
    assert any(json.loads(r['completion'][0]['content'])['action']['op']=='train' for r in rows)
    e=create_episode(cfg,4,'knowledge')
    e.step({'op':'train','steps':1})
    assert 'retention' in e.finish()


def checkpoint_config(student_config, **options):
    cfg=joint_config(student_config)
    return replace(cfg,action_budget=20,gradient_budget=8,example_budget=64,
        allowed_ops=(*cfg.allowed_ops,'checkpoint','restore','delete_checkpoint'),
        backend_options={**cfg.backend_options,'checkpoint_slots':2,**options})


def test_checkpoint_restores_optimizer_recipe_and_never_refunds_work(student_config):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(checkpoint_config(student_config),12,'knowledge')
    e.step({'op':'configure','recipe':{**DEFAULT,'context_mode':'source'}})
    assert e.step({'op':'train','steps':1})['valid']
    e.step({'op':'evaluate'})
    assert e.step({'op':'checkpoint','slot':0})['valid']
    saved=copy.deepcopy(e.state)
    reference=e.clone()
    e.step({'op':'train','steps':1,'lr':.001})
    spent=e.training_tokens
    e.step({'op':'reset'})
    cost=e.total_cost
    assert e.step({'op':'restore','slot':0})['valid']
    assert e.training_tokens==spent and e.gradient_steps==2 and e.total_cost>cost
    assert e.recipe['context_mode']=='source' and e.feedback_state_version==e.state_version
    assert all(torch.equal(v,saved['adapter'][k]) for k,v in e.state['adapter'].items())
    # Restoring Adam moments must give the same next update as an untouched clone.
    e.step({'op':'train','steps':1})
    reference.step({'op':'train','steps':1})
    for key,value in e.state['adapter'].items():
        torch.testing.assert_close(value,reference.state['adapter'][key],rtol=0,atol=0)
    assert e.finish()['backend_usage']['checkpoint_restores']==1


def test_checkpoint_budget_atomic_replacement_and_clone_isolation(student_config):
    e=create_episode(checkpoint_config(student_config),8,'knowledge')
    assert e.step({'op':'checkpoint','slot':0})['valid']
    byte_count=e.snapshot()['checkpoints']['tensor_bytes_used']
    e.checkpoint_bytes_limit=byte_count
    assert e.step({'op':'checkpoint','slot':0})['valid'] # overwrite does not double count
    assert not e.step({'op':'checkpoint','slot':1})['valid']
    assert not e.step({'op':'restore','slot':True})['valid']
    clone=e.clone()
    clone.step({'op':'delete_checkpoint','slot':0})
    assert 0 in e.checkpoints and not clone.checkpoints
    assert not clone.step({'op':'restore','slot':0})['valid']
    assert e.snapshot()['checkpoints']['tensor_bytes_used']==byte_count


def test_checkpoint_stale_feedback_and_mode_isolation(student_config):
    e=create_episode(checkpoint_config(student_config),19,'knowledge')
    e.step({'op':'train','steps':1})
    e.step({'op':'checkpoint','slot':0})
    e.step({'op':'restore','slot':0})
    assert e.feedback_state_version==-1
    e.adaptation_mode='neither'
    assert not e.step({'op':'restore','slot':0})['valid']
    obs=e.snapshot()
    assert set(obs['checkpoints'])=={'enabled','slots','tensor_bytes_limit','tensor_bytes_used','occupied_slots'}
    assert '"adapter":' not in json.dumps(obs)
    assert 'lora_B' not in json.dumps(obs)


def test_checkpoint_teacher_demonstrates_public_save(student_config):
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=checkpoint_config(student_config)
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1),1))
    ops=[json.loads(r['completion'][0]['content'])['action']['op'] for r in rows]
    assert 'checkpoint' in ops and ops.index('checkpoint')<ops.index('train')


def test_checkpoint_ablation_keeps_comparable_task_identity(student_config):
    from weight_space_env.meta.trial_evaluation import run,compare
    cfg=checkpoint_config(student_config)
    observed=[]
    def policy(obs):
        observed.append(obs['actions']['allowed'])
        return {'action':{'op':'stop'},'memory':''}
    a=run(cfg,TrialConfig(episodes=1),lambda:policy,cases=1)
    b=run(cfg,TrialConfig(episodes=1,checkpoint_mode='disabled'),lambda:policy,cases=1)
    assert 'checkpoint' in observed[0] and 'checkpoint' not in observed[1]
    compare(a['records'],b['records'])
    e=create_episode(cfg,2,'knowledge');e.checkpoints_enabled=False
    assert not e.step({'op':'checkpoint','slot':0})['valid']
    assert not e.checkpoints


@pytest.mark.parametrize('strategy',['direct','revise'])
def test_harness_artifact_roundtrip_matches_live_inference(student_config,tmp_path,strategy):
    from weight_space_env.meta.harness import DEFAULT,revision_question
    from weight_space_env.meta.deployment import export_harness,HarnessRunner
    e=create_episode(joint_config(student_config),22,'knowledge')
    e.step({'op':'train','steps':1})
    e.step({'op':'configure','recipe':{**DEFAULT,'context_mode':'source','strategy':strategy}})
    question='What is the code of item_123?'
    context=e._context(e.recipe)
    prompt=question
    if strategy=='revise':
        prompt=revision_question(question,e.engine.generate(e.state,question,context)['answer'])
    expected=e.engine.generate(e.state,prompt,context)['answer']
    path=tmp_path/'artifact'
    metadata=export_harness(e,path)
    assert set(metadata)=={'format','student','student_fingerprint','adapter_sha256','context','strategy','recipe','provenance'}
    runner=HarnessRunner(path,device='cpu')
    result=runner.answer(question)
    assert result['answer']==expected and result['solver_calls']==(2 if strategy=='revise' else 1)
    assert runner.engine is e.engine
    assert runner.state['optimizer'] is None
    for key,value in e.state['adapter'].items():
        torch.testing.assert_close(value,runner.state['adapter'][key],rtol=0,atol=0)
    with pytest.raises(FileExistsError):
        export_harness(e,path)


def test_artifact_rejects_corruption_and_base_identity_changes(student_config,tmp_path):
    from weight_space_env.meta.deployment import export_harness,HarnessRunner
    e=create_episode(harness_config(student_config),3,'knowledge')
    path=tmp_path/'artifact';export_harness(e,path)
    metadata=json.loads((path/'artifact.json').read_text())
    changed={**metadata,'student_fingerprint':'different'}
    (path/'artifact.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='identity'):
        HarnessRunner(path)
    (path/'artifact.json').write_text(json.dumps(metadata))
    with (path/'adapter.safetensors').open('ab') as stream:
        stream.write(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):
        HarnessRunner(path)


def test_adapt_export_never_scores_query_and_only_one_attempt(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.deployment import adapt_and_export
    from weight_space_env.meta.harness import HarnessEpisode,joint_policy
    e=create_episode(joint_config(student_config),2,'knowledge')
    original=HarnessEpisode._score
    def public_only(self,rows,recipe,state=None):
        assert rows is not self.task.query
        return original(self,rows,recipe,state)
    monkeypatch.setattr(HarnessEpisode,'_score',public_only)
    monkeypatch.setattr(HarnessEpisode,'finish',lambda self:pytest.fail('must not score query'))
    result=adapt_and_export(e,joint_policy,TrialConfig(episodes=4),tmp_path/'export')
    assert result['private_evaluation_performed'] is False and result['gradient_steps']==1
    assert e.gradient_steps==0 and not e.done
    assert result['invalid_actions']==0


@pytest.mark.parametrize('exact',[False,True])
def test_harness_batched_direct_matches_per_example_metrics_and_tokens(student_config,monkeypatch,exact):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(harness_config(student_config,query_exact_match=exact),31,'knowledge')
    monkeypatch.setattr(e.engine,'batch_size',4)
    rows=e.task.query
    values=[e.engine.evaluate(e.state,[row],exact=exact) for row in rows]
    score,usage=e._score(rows,DEFAULT)
    for key,value in score.items():
        assert value==pytest.approx(sum(v[key] for v in values)/len(values),rel=1e-5,abs=1e-6)
    tokens=sum(v['tokens']+v.get('generation_tokens',0) for v in values)
    if exact:
        tokens+=sum(e.engine.encode(row)[2] for row in rows)
    assert usage=={'solver_calls':len(rows)*(1+int(exact)),'solver_tokens':tokens}


def test_harness_batch_reduces_forward_calls_and_isolates_oversized_rows(student_config,monkeypatch):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(harness_config(student_config),32,'knowledge')
    monkeypatch.setattr(e.engine,'batch_size',4)
    rows=e.task.query*4
    calls=[]
    hook=e.engine.model.register_forward_hook(lambda *args:calls.append(1))
    try:
        e._score(rows,DEFAULT)
        assert len(calls)==3  # 12 examples / batch size 4
        calls.clear()
        good=e._score([rows[0]],DEFAULT)[0]
        calls.clear()
        mixed,usage=e._score([rows[0],{'input':'x '*3000,'output':'x'}],DEFAULT)
        assert len(calls)==1
        assert mixed['score']==pytest.approx(good['score']/2)
        assert mixed['loss']==pytest.approx((good['loss']+100)/2)
        assert usage['solver_calls']==2
        calls.clear()
        bad,_=e._score([{'input':'x '*3000,'output':'x'}],DEFAULT)
        assert calls==[] and bad['score']==0
    finally:
        hook.remove()


def test_batched_generation_matches_singletons_with_unequal_prompts(student_config):
    e=create_episode(harness_config(student_config),7,'knowledge')
    questions=['Short?', 'A considerably longer question with several different words?', 'Third.']
    expected=[e.engine.generate(e.state,q) for q in questions]
    actual=e.engine.generate_many(e.state,questions)
    assert actual==expected
    assert e.engine.generate_many(e.state,[])==[]


def test_generation_left_padding_eos_accounting_and_chunks(student_config,monkeypatch):
    e=create_episode(harness_config(student_config),8,'knowledge')
    monkeypatch.setitem(e.engine.options,'generation_batch_size',2)
    eos=e.engine.tokenizer.eos_token_id
    token=e.engine.tokenizer.encode('a',add_special_tokens=False)[0]
    calls=[]
    def generate(input_ids,attention_mask,generation_config):
        calls.append((input_ids.clone(),attention_mask.clone()))
        # First row finishes immediately; remaining generated padding is not usage.
        out=torch.tensor([[eos,eos,eos]]+[[token,token,eos]]*(len(input_ids)-1),device=input_ids.device)
        return torch.cat([input_ids,out],dim=1)
    monkeypatch.setattr(e.engine.model,'generate',generate)
    questions=['x','a much longer query','z']
    out=e.engine.generate_many(e.state,questions)
    assert len(calls)==2
    assert [r['completion_tokens'] for r in out]==[1,3,1]
    assert (calls[0][1][:,-1]==1).all()
    assert (calls[0][1][0,:-out[0]['prompt_tokens']]==0).all()
    assert out[0]['prompt_tokens']<out[1]['prompt_tokens']


def continual_config(student_config):
    cfg=checkpoint_config(student_config)
    return replace(cfg,backend='continual_harness',allowed_ops=(*cfg.allowed_ops,'advance_task'),
        action_budget=24,backend_options={**cfg.backend_options,'sequence_length':3,'evaluation_budget':6})


def test_continual_transition_preserves_weights_optimizer_and_global_budgets(student_config):
    from weight_space_env.meta.harness import DEFAULT
    e=create_episode(continual_config(student_config),6,'knowledge')
    e.step({'op':'train','steps':1})
    state=copy.deepcopy(e.state)
    e.step({'op':'checkpoint','slot':0})
    before=e.total_cost;tokens=e.training_tokens
    assert e.step({'op':'advance_task'})['valid']
    assert e.index==1 and e.actions_used==3 and e.gradient_steps==1
    assert e.training_tokens==tokens and e.total_cost>before
    assert e.recipe==DEFAULT and not e.checkpoints and e.feedback_state_version==-1
    for key,value in state['adapter'].items():
        torch.testing.assert_close(e.state['adapter'][key],value,rtol=0,atol=0)
    assert e.state['optimizer_kind']==state['optimizer_kind']
    clone=e.clone();clone.step({'op':'advance_task'})
    assert e.index==1 and clone.index==2
    assert clone.engine is e.engine


def test_continual_terminal_matrix_and_early_stop_penalty(student_config,monkeypatch):
    from weight_space_env.meta.harness import HarnessEpisode
    e=create_episode(continual_config(student_config),7,'knowledge')
    scores=[]
    original=HarnessEpisode._score
    def checked(self,rows,recipe,state=None):
        if rows is self.task.query:
            scores.append(self.task.task_id)
            assert e.done
        return original(self,rows,recipe,state)
    monkeypatch.setattr(HarnessEpisode,'_score',checked)
    e.step({'op':'train','steps':1})
    e.step({'op':'stop'})
    assert not scores
    result=e.finish()
    assert len(scores)==9
    assert result['continual']['visited_tasks']==1 and result['continual']['total_tasks']==3
    assert result['final_query']['score']==pytest.approx(sum(r['score'] for r in result['continual']['final'])/3)
    assert result==e.finish() and len(scores)==9


def test_continual_baseline_sft_and_budget_accounting(student_config):
    from weight_space_env.meta.continual import continual_policy
    from weight_space_env.meta.interactive_training import interactive_sft_rows,student_runtime_config
    from weight_space_env.meta.trial_evaluation import run,compare
    cfg=continual_config(student_config)
    report=run(cfg,TrialConfig(episodes=1),lambda:continual_policy,cases=1)
    row=report['records'][0]
    assert row['last_task_coverage']==1 and row['gradient_steps']==3 and row['invalid_actions']==0
    compare(report['records'],report['records'])
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1),1))
    assert any(json.loads(r['completion'][0]['content'])['action']['op']=='advance_task' for r in rows)
    identity=student_runtime_config({'meta_env':asdict(cfg),'use_cpu':True})['student_runtime_identity']
    assert identity['continual_revision'] and identity['harness_revision']


def test_continual_backward_transfer_formula_and_ablation_routing(student_config,monkeypatch):
    from weight_space_env.meta.continual import continual_policy
    from weight_space_env.meta.ablations import variants
    cfg=continual_config(student_config)
    e=create_episode(cfg,29,'knowledge')
    e.step({'op':'advance_task'});e.step({'op':'advance_task'});e.step({'op':'stop'})
    values=iter([.1,.8,.5, .2,.7,.9, .3,.6,.6])
    def score(*args,**kwargs):
        value=next(values)
        return {'score':value,'loss':1-value,'content_loss':1-value,'content_score':value},{'solver_calls':1,'solver_tokens':1}
    for stage in e.stages:
        monkeypatch.setattr(stage,'_score',score)
    result=e.finish()
    assert result['continual']['backward_transfer']==pytest.approx(-.05)
    assert result['continual']['mean_forgetting']==pytest.approx(.15)
    assert result['final_query']['score']==pytest.approx(2/3)
    assert 'weights_only' in variants(cfg,TrialConfig())
    real=create_episode(cfg,30,'knowledge')
    run=run_trial(real,continual_policy,TrialConfig(episodes=1,history_actions=0,adaptation_mode='weights_only'))
    assert run['last_task_coverage']==1 and run['invalid_actions']==0
    assert run['gradient_steps']==3


def replay_config(student_config, **options):
    cfg=continual_config(student_config)
    return replace(cfg,action_budget=30,allowed_ops=(*cfg.allowed_ops,'remember','replay','forget'),
        backend_options={**cfg.backend_options,'replay_slots':2,'replay_tokens':2048,**options})


def test_replay_uses_only_selected_public_pairs_and_global_budgets(student_config,monkeypatch):
    e=create_episode(replay_config(student_config),41,'knowledge')
    old=copy.deepcopy(e.task.support[0])
    assert e.step({'op':'remember','slot':0,'support_id':0})['valid']
    e.step({'op':'advance_task'})
    current=copy.deepcopy(e.task.support[1])
    before={k:v.clone() for k,v in e.state['adapter'].items()}
    actual=[]
    train=e.engine.train
    def recorded(state,encoded,*args):
        actual.extend(encoded)
        return train(state,encoded,*args)
    monkeypatch.setattr(e.engine,'train',recorded)
    assert e.step({'op':'replay','slots':[0],'current_ids':[1],'steps':1})['valid']
    assert actual==[e.engine.encode(old,''),e.engine.encode(current,'')]
    assert e.gradient_steps==e.replay_gradient_steps==1
    assert e.gradient_examples==e.replay_examples==2
    assert e.training_tokens==sum(len(r[0]) for r in actual)
    assert any(not torch.equal(v,before[k]) for k,v in e.state['adapter'].items())
    e.step({'op':'reset'})
    assert e.gradient_steps==1 and e.replay_buffer[0]['row']==old


def test_replay_capacity_atomicity_slot_validation_and_clone_isolation(student_config):
    e=create_episode(replay_config(student_config),42,'knowledge')
    assert e.step({'op':'remember','slot':0,'support_id':0})['valid']
    tokens=e.replay_buffer[0]['tokens']
    e.replay_token_limit=tokens
    assert e.step({'op':'remember','slot':0,'support_id':0})['valid']
    assert not e.step({'op':'remember','slot':1,'support_id':0})['valid']
    assert not e.step({'op':'remember','slot':True,'support_id':0})['valid']
    assert not e.step({'op':'remember','slot':0,'support_id':999})['valid']
    assert not e.step({'op':'replay','slots':[0,0]})['valid']
    assert len(e.replay_buffer)==1 and e.gradient_steps==0
    clone=e.clone();clone.step({'op':'forget','slot':0})
    assert e.replay_buffer and not clone.replay_buffer


def test_replay_failed_update_charges_work_without_changing_weights(student_config,monkeypatch):
    e=create_episode(replay_config(student_config),43,'knowledge')
    e.step({'op':'remember','slot':0,'support_id':0})
    before={k:v.clone() for k,v in e.state['adapter'].items()}
    def fail(*args,**kwargs):
        raise FloatingPointError('failed replay')
    monkeypatch.setattr(e.engine,'train',fail)
    assert not e.step({'op':'replay','slots':[0]})['valid']
    assert e.gradient_steps==e.replay_gradient_steps==1 and e.training_tokens>0
    assert all(torch.equal(v,before[k]) for k,v in e.state['adapter'].items())


def test_replay_ablation_and_teacher(student_config):
    from weight_space_env.meta.continual import continual_policy
    from weight_space_env.meta.ablations import variants
    from weight_space_env.meta.trial_evaluation import run,compare
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=replay_config(student_config)
    options=TrialConfig(episodes=1)
    a=run(cfg,options,lambda:continual_policy,cases=1)
    b=run(cfg,replace(options,replay_mode='disabled'),lambda:continual_policy,cases=1)
    assert a['records'][0]['backend_usage']['replay_gradient_steps']==2
    assert b['records'][0]['backend_usage']['replay_gradient_steps']==0
    assert a['records'][0]['last_task_coverage']==b['records'][0]['last_task_coverage']==1
    assert a['records'][0]['invalid_actions']==b['records'][0]['invalid_actions']==0
    compare(a['records'],b['records'])
    assert 'no_replay' in variants(cfg,options)
    rows=list(interactive_sft_rows(cfg,options,1))
    ops=[json.loads(r['completion'][0]['content'])['action']['op'] for r in rows]
    assert 'remember' in ops and 'replay' in ops
    e=create_episode(cfg,1,'knowledge');e.replay_enabled=False
    assert not e.step({'op':'remember','slot':0,'support_id':0})['valid']
    e.replay_enabled=True;e.step({'op':'remember','slot':0,'support_id':0});e.adaptation_mode='harness_only'
    assert 'replay' not in e.snapshot()['actions']['allowed']
    assert not e.step({'op':'replay','slots':[0]})['valid']


@pytest.mark.parametrize('mode',['cycle','shuffle'])
def test_mixed_sequences_are_reproducible_and_cover_declared_families(student_config,mode):
    from weight_space_env.meta.continual import continual_policy
    cfg=replay_config(student_config)
    families=['knowledge','rewrite','classification','extraction']
    cfg=replace(cfg,families=tuple(families),action_budget=32,gradient_budget=10,
        backend_options={**cfg.backend_options,'sequence_mode':mode,'sequence_families':families,'sequence_length':4})
    a=create_episode(cfg,51,'rewrite');b=create_episode(cfg,51,'rewrite')
    assert a.sequence_families==b.sequence_families and a.fingerprint==b.fingerprint
    assert a.sequence_families[0]=='rewrite' and set(a.sequence_families)==set(families)
    assert [s.family for s in a.stages]==a.sequence_families
    result=run_trial(a,continual_policy,TrialConfig(episodes=1,history_actions=0))
    assert result['last_task_coverage']==1 and result['invalid_actions']==0
    assert result['episodes'][0]['continual']['family_order']==a.sequence_families


def test_mixed_sequence_pool_survives_cell_evaluation(student_config):
    from weight_space_env.meta.trial_evaluation import run_cells
    from weight_space_env.meta.continual import continual_policy
    cfg=replay_config(student_config)
    cfg=replace(cfg,families=('knowledge','rewrite'),backend_options={**cfg.backend_options,
        'sequence_mode':'cycle','sequence_families':['knowledge','rewrite'],'sequence_length':2})
    report=run_cells(cfg,TrialConfig(episodes=1),lambda:continual_policy,
        [{'name':f,'family':f} for f in cfg.families],cases=1)
    for row in report['records']:
        order=row['episodes'][0]['continual']['family_order']
        assert order[0]==row['task'] and set(order)==set(cfg.families)


def test_resource_profile_actual_harness_limits_and_task_identity(student_config):
    from weight_space_env.meta.curriculum import TaskCurriculum, cell_config
    cfg = harness_config(student_config, enable_training=True)
    cfg = replace(cfg, allowed_ops=(*cfg.allowed_ops, 'train'))
    scheduler = TaskCurriculum(cfg, {'budget_profiles':[
        {'name':'low','overrides':{'gradient_budget':1,'example_budget':8},
         'resource_limits':{'evaluation_budget':0,'training_token_budget':1}},
        {'name':'high','overrides':{'gradient_budget':2,'example_budget':16},
         'resource_limits':{'evaluation_budget':2,'training_token_budget':8192}}]})
    a, b = [create_episode(cell_config(cfg,c),19,'knowledge') for c in scheduler.cells[:2]]
    assert asdict(a.task) == asdict(b.task)
    assert a.engine is b.engine
    assert a.snapshot()['budgets']['training_tokens_remaining'] == 1
    assert b.snapshot()['budgets']['evaluations_remaining'] == 2
    before = copy.deepcopy(a.state)
    a.step({'op':'train','steps':1,'lr':.001,'optimizer':'adamw'})
    assert a.invalid_actions == 1
    assert all(torch.equal(before['adapter'][k], a.state['adapter'][k]) for k in before['adapter'])
    b.step({'op':'evaluate'})
    assert b.invalid_actions == 0 and b.evaluations == 1


def test_harness_selective_training_charges_only_selected_examples(student_config, monkeypatch):
    cfg = harness_config(student_config, enable_training=True)
    cfg = replace(cfg, allowed_ops=(*cfg.allowed_ops,'train'), gradient_budget=4, example_budget=4)
    e = create_episode(cfg,13,'knowledge')
    captured = []
    train = e.engine.train
    def capture(state, rows, *args):
        captured.extend(rows)
        return train(state, rows, *args)
    monkeypatch.setattr(e.engine, 'train', capture)
    expected = e.engine.encode(e.task.support[1], '')
    before = copy.deepcopy(e.state)
    e.step({'op':'train','ids':[1],'steps':1})
    assert e.invalid_actions == 0 and e.gradient_examples == 1
    assert captured == [expected]
    assert e.training_tokens == len(expected[0])
    assert any(not torch.equal(before['adapter'][k], e.state['adapter'][k]) for k in before['adapter'])
    for ids in ([], [0,0], [True], [-1], [len(e.task.support)], '0'):
        e.step({'op':'train','ids':ids})
    assert e.invalid_actions == 6
    assert e.gradient_steps == 1 and e.gradient_examples == 1


def test_noise_profile_evaluation_writes_reports(student_config, tmp_path):
    from weight_space_env.meta.curriculum import TaskCurriculum
    from weight_space_env.meta.trial_evaluation import run_cells, baseline, write_run
    cfg = harness_config(student_config)
    cells = TaskCurriculum(cfg, {'noise_profiles':[
        {'name':'clean','support_noise':0.}, {'name':'noisy','support_noise':1.}]}).cells
    report = run_cells(cfg, TrialConfig(episodes=1), lambda:baseline('noop'), cells, cases=2)
    rows = report['records']
    assert len({r['case_id'] for r in rows}) == 8
    assert [r['seed'] for r in rows[:2]] == [r['seed'] for r in rows[2:4]]
    assert [r['last_query_score'] for r in rows[:2]] == [r['last_query_score'] for r in rows[2:4]]
    write_run(report,tmp_path)
    scores = json.loads((tmp_path/'noise_scorecards.json').read_text())
    assert set(scores) == {'clean','noisy'}
    assert all(s['validation']['coverage_complete'] for s in scores.values())


def test_selection_intervention_executes_all_support_and_preserves_caps(student_config,tmp_path):
    from weight_space_env.meta.ablations import run_suite, variants
    cfg = harness_config(student_config, enable_training=True)
    cfg = replace(cfg, allowed_ops=(*cfg.allowed_ops,'train'), gradient_budget=1, example_budget=8)
    def policy(obs):
        return {'action':{'op':'train','ids':[0],'steps':1} if obs['budgets']['gradient_steps_remaining'] else {'op':'stop'},'memory':''}
    options = TrialConfig(episodes=1,memory_chars=0)
    result = run_suite(cfg,options,lambda:policy,tmp_path,cases=2,selected=['no_train_selection'])
    assert result['status']=='complete'
    a,b = [[json.loads(s) for s in (tmp_path/name/'episodes.jsonl').read_text().splitlines()]
           for name in ('reference','no_train_selection')]
    for left,right in zip(a,b):
        assert left['scenario_digest']==right['scenario_digest']
        assert left['budget_caps']==right['budget_caps']
        assert left['gradient_examples']==1 and right['gradient_examples']==cfg.support_size
        assert left['invalid_actions']==right['invalid_actions']==0
    assert 'no_train_selection' not in variants(cfg,replace(options,train_selection_mode='all_support'))
    with pytest.raises(ValueError,match='train_selection_mode'):
        replace(options,train_selection_mode='invalid')


def test_selection_intervention_survives_continual_advance_clone_and_reset(student_config):
    e = create_episode(continual_config(student_config),31,'knowledge')
    e.train_selection_mode = 'all_support'
    clone = e.clone()
    clone.step({'op':'advance_task'})
    clone.step({'op':'reset'})
    assert clone.snapshot()['train_selection_mode']=='all_support'
    assert all(s.train_selection_mode=='all_support' for s in clone.stages)
    assert e.index==0 and clone.index==1
    clone.step({'op':'train','ids':[0],'steps':1})
    assert clone.gradient_examples==len(clone.current.task.support)
    assert clone.invalid_actions==0


def test_selection_intervention_cannot_exceed_example_budget(student_config):
    cfg = harness_config(student_config, enable_training=True)
    cfg = replace(cfg,allowed_ops=(*cfg.allowed_ops,'train'),gradient_budget=1,example_budget=1)
    e = create_episode(cfg,42,'knowledge')
    e.train_selection_mode='all_support'
    e.step({'op':'train','ids':[0],'steps':1})
    assert e.invalid_actions==1
    assert e.gradient_examples==0 and e.gradient_steps==0 and e.training_tokens==0


def selection_teacher_config(student_config):
    cfg = harness_config(student_config,enable_training=True,checkpoint_slots=2,
                         teacher_support_search=True,evaluation_budget=3)
    return replace(cfg,allowed_ops=(*cfg.allowed_ops,'train','checkpoint','restore','delete_checkpoint'),
                   action_budget=20,gradient_budget=3,example_budget=32)


def test_selection_teacher_is_causal_paid_and_replayable(student_config,monkeypatch):
    from weight_space_env.meta.harness import HarnessEpisode,teacher_plan
    cfg=selection_teacher_config(student_config)
    episode=create_episode(cfg,61,'knowledge')
    original=HarnessEpisode._score
    def checked(self,rows,recipe,state=None):
        assert rows is not self.task.query
        return original(self,rows,recipe,state)
    monkeypatch.setattr(HarnessEpisode,'_score',checked)
    monkeypatch.setattr(HarnessEpisode,'finish',lambda self:pytest.fail('teacher must never finish/query'))
    plan=teacher_plan(episode)['plan']
    assert [a['ids'] for a in plan if a['op']=='train']==[[0],[1],[0,1]]
    assert plan[0]=={'op':'checkpoint','slot':0}
    assert plan[-2]['op']=='restore' and plan[-1]=={'op':'stop'}
    replay=episode.clone()
    for action in plan:
        assert replay.step(action)['valid']
    assert replay.gradient_steps==3 and replay.gradient_examples==4
    assert replay.evaluations==3 and replay.training_tokens>0
    assert replay.feedback['score']>=episode.feedback['score']
    assert episode.actions_used==0 and episode.gradient_steps==0


def test_selection_teacher_respects_disabled_selection_and_sft_mode(student_config):
    from weight_space_env.meta.harness import teacher_plan,selection_teacher_plan
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=selection_teacher_config(student_config)
    e=create_episode(cfg,62,'knowledge')
    e.train_selection_mode='all_support'
    assert selection_teacher_plan(e) is None
    assert not any('ids' in a for a in teacher_plan(e)['plan'] if a['op']=='train')
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1,train_selection_mode='all_support'),1))
    actions=[json.loads(r['completion'][0]['content'])['action'] for r in rows]
    assert not any('ids' in a for a in actions if a['op']=='train')
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1),1))
    assert any('ids' in json.loads(r['completion'][0]['content'])['action'] for r in rows)


def test_selection_teacher_tight_budgets_never_overrun(student_config):
    from weight_space_env.meta.harness import teacher_plan
    cfg=selection_teacher_config(student_config)
    cfg=replace(cfg,action_budget=8,gradient_budget=1,example_budget=1)
    e=create_episode(cfg,63,'knowledge')
    plan=teacher_plan(e)['plan']
    for action in plan:
        assert e.step(action)['valid']
    assert e.done and e.gradient_steps==1 and e.gradient_examples==1
    assert e.actions_used<=8 and e.evaluations<=3


def test_cross_student_cli_matches_tasks_and_compares_within_student(student_config,tmp_path,monkeypatch):
    import sys
    from examples.smoke_student import tiny_base
    from weight_space_env.meta.cli import main
    from weight_space_env.meta.trial_evaluation import compare
    from weight_space_env.meta.student_suite import task_keys
    target=tmp_path/'target'
    tiny_base(target)
    cfg=selection_teacher_config(student_config)
    config_path=tmp_path/'config.json'
    config_path.write_text(json.dumps({'meta_env':asdict(cfg),'trial':{'episodes':1},
        'curriculum':{'cells':[{'name':'k','family':'knowledge'}]}}))
    targets=tmp_path/'targets.json'
    targets.write_text(json.dumps({'tiny':{'model':str(target)}}))
    out=tmp_path/'evaluation'
    monkeypatch.setattr(sys,'argv',['metalearning-env','trial','--config',str(config_path),
        '--baseline','harness_joint','--student-suite',str(targets),'--references','noop',
        '--cells','--cases','2','--splits','test_id','test_ood','--output-dir',str(out)])
    main()
    report=json.loads((out/'students.json').read_text())
    assert report['status']=='complete'
    assert report['students']['source']['student_digest'] != report['students']['tiny']['student_digest']
    rows=[]
    for name in ('source','tiny'):
        stats=report['students'][name]['comparisons']['noop']
        assert stats['direction']=='candidate_minus_reference'
        assert set(stats['by_split'])=={'test_id','test_ood'}
        rows.append([json.loads(line) for line in (out/name/'candidate'/'episodes.jsonl').read_text().splitlines()])
        assert all(r['gradient_steps']==1 and r['invalid_actions']==0 for r in rows[-1])
    assert task_keys(rows[0])==task_keys(rows[1])
    with pytest.raises(ValueError,match='initial states'):
        compare(*rows)


def test_student_suite_restricts_overrides_and_does_not_inherit_revision(student_config):
    from weight_space_env.meta.student_suite import student_configs
    cfg=copy.deepcopy(student_config)
    cfg.backend_options['student']['revision']='source-commit'
    for spec in ({'model':'new','rank':32},{'model':'new','device':'cuda:0'},
                 {'model':cfg.backend_options['student']['model']}):
        with pytest.raises(ValueError):
            student_configs(cfg,{'other':spec})
    for name in ('source','../invalid',''):
        with pytest.raises(ValueError):
            student_configs(cfg,{name:{'model':'new'}})
    result=student_configs(cfg,{'other':{'model':'new'}})
    assert 'revision' not in result['other'].backend_options['student']
    assert cfg.backend_options['student']['revision']=='source-commit'


def test_chain_composition_from_public_facts_and_partition_isolation(student_config):
    from weight_space_env.meta.llm_tasks import public_augmentations
    cfg=replace(student_config,families=('knowledge_chain',),query_size=6)
    for split in ('train','test_id','test_ood'):
        task=sample_text_task(replace(cfg,split=split),23,'knowledge_chain')
        facts={f['entity']:f['value'] for f in task.public_facts}
        assert all('user_' not in row['input'] for row in task.support+task.pool)
        generated=public_augmentations({'task':task.family,'public_facts':task.public_facts})
        atomic=public_augmentations({'task':task.family,'public_facts':task.public_facts},compose=False)
        assert len(atomic)==len(generated)
        assert all(r['output'].startswith('box_') for r in atomic if 'user_' in r['input'])
        assert len(generated)==6
        for i,row in enumerate(task.query):
            entity,=[k for k in facts if k in row['input']]
            assert entity.startswith('user_')==bool(i%2)
            assert row['output']==(facts[facts[entity]] if i%2 else facts[entity])
            assert any(entity in ex['input'] and row['output']==ex['output'] for ex in generated)
        all_rows=task.support+task.pool+task.feedback+task.query+generated
        assert len({r['input'] for r in all_rows})==len(all_rows)


def test_closed_book_context_is_training_only_and_export_is_standalone(student_config,tmp_path,monkeypatch):
    cfg=replace(student_config,families=('knowledge_chain',),backend_options={
        **student_config.backend_options,'closed_book':True,'query_exact_match':True})
    e=create_episode(cfg,17,'knowledge_chain')
    evaluate=e.engine.evaluate
    def guard(state,rows,context='',**kwargs):
        assert context==''
        return evaluate(state,rows,context,**kwargs)
    monkeypatch.setattr(e.engine,'evaluate',guard)
    assert e.step({'op':'context','mode':'source'})['valid']
    assert e._context() and e.feedback==e.initial_feedback
    before=e.clone().finish()
    assert before['query_gain']==0 and before['context_mode']=='none'
    assert e.step({'op':'train','steps':1,'lr':.001})['valid']
    assert e.training_tokens==sum(len(e.engine.encode(r,e._context())[0]) for r in e.dataset)
    out=e.finish()
    assert out['training_context_mode']=='source' and out['context_mode']=='none'
    groups=out['final_query']['groups']
    assert groups['two_hop']['examples']==1 and groups['direct']['examples']==2
    for key in ('score','exact_match','content_loss'):
        assert sum(g[key]*g['examples'] for g in groups.values())/3==pytest.approx(out['final_query'][key])
    e.export(tmp_path)
    saved=json.loads((tmp_path/'adaptation.json').read_text())
    assert saved['context']=='' and saved['dataset']==[] and saved['selected_ids']==[]
    assert saved['closed_book'] and saved['context_mode']=='none'


def test_compilation_trial_scores_and_synthesis(student_config):
    from weight_space_env.meta.scorecard import paired_scorecard
    from weight_space_env.meta.trial_evaluation import baseline,run
    cfg=replace(student_config,families=('knowledge_chain',),backend_options={
        **student_config.backend_options,'closed_book':True,'synthetic_budget':6})
    opts=TrialConfig(episodes=1)
    a,b=[run(cfg,opts,lambda:baseline(name),cases=2)['records'] for name in ('noop','source_synthesis')]
    assert all(r['backend_usage']['synthetic_examples']==6 and r['gradient_steps']>0 and not r['invalid_actions'] for r in b)
    metrics=paired_scorecard(a,b)['by_split']['test_id']['metrics']
    assert 'last_direct_gain' in metrics and 'last_two_hop_gain' in metrics


def distillation_config(cfg,**options):
    return replace(cfg,allowed_ops=(*cfg.allowed_ops,'distill'),backend_options={
        **cfg.backend_options,'closed_book':True,'teacher_budget':2,'teacher_cost':.01,**options})


def test_distill_public_only_budget_and_verified_labels(student_config,monkeypatch):
    cfg=distillation_config(student_config)
    e=create_episode(cfg,80,'knowledge')
    branch=e.clone()
    assert branch.teacher is e.engine
    assert branch.step({'op':'train','lr':.001})['valid']
    before=copy.deepcopy(branch.state)
    def generate(state,questions,context):
        assert questions==[branch.task.pool[0]['input']]
        assert context==branch.task.source
        assert state['optimizer'] is None
        assert all(torch.equal(t,e.engine.initial[k]) for k,t in state['adapter'].items())
        return [{'answer':'wrong','prompt_tokens':17,'completion_tokens':2}]
    monkeypatch.setattr(branch.teacher,'generate_many',generate)
    action={'op':'distill','ids':[0]}
    assert branch.step(action)['valid']
    assert branch.dataset[-1]['origin']=='teacher' and branch.dataset[-1]['output']=='wrong'
    assert branch.labels_used==0 and branch.teacher_calls==1 and branch.teacher_tokens==19
    assert all(torch.equal(t,before['adapter'][k]) for k,t in branch.state['adapter'].items())
    assert not branch.step(action)['valid']
    assert branch.step({'op':'label','ids':[0]})['valid']
    assert branch.dataset[-1]['output']==branch.task.pool[0]['output'] and branch.labels_used==1
    assert branch.step({'op':'reset'})['valid']
    assert branch.teacher_calls==1 and e.teacher_calls==0 and not e.distilled
    assert branch.finish()['backend_usage']['teacher_calls']==1
    monkeypatch.setattr(e.teacher,'generate_many',lambda *args:pytest.fail('expected shared inference'))
    assert e.step(action)['valid']
    assert e.teacher_calls==1 and e.teacher_tokens==19
    assert e.total_cost==pytest.approx(.01+cfg.action_cost)
    assert e.step({'op':'train','lr':.001,'ids':[len(e.dataset)-1],'steps':1})['valid']
    assert e.gradient_examples==1


def test_bad_teacher_answers_charge_without_partial_dataset(student_config,monkeypatch):
    e=create_episode(distillation_config(student_config),81,'knowledge')
    before=copy.deepcopy(e.dataset)
    monkeypatch.setattr(e.teacher,'generate_many',lambda *args:[
        {'answer':a,'prompt_tokens':3,'completion_tokens':1} for a in ('ok','')])
    assert not e.step({'op':'distill','ids':[0,1]})['valid']
    assert e.teacher_calls==2 and e.teacher_tokens==8 and e.dataset==before
    assert e.total_cost==pytest.approx(.02+e.config.action_cost+e.config.invalid_cost)
    assert not e.step({'op':'distill','ids':[0]})['valid']
    assert e.teacher_calls==2


@pytest.mark.parametrize('separate',[False,True])
def test_real_teacher_generates_without_changing_student(student_config,tmp_path,separate):
    from examples.smoke_student import tiny_base
    from weight_space_env.meta.interactive_training import student_runtime_config
    path=tmp_path/'tiny'
    tiny_base(path)
    role='teacher' if separate else 'student'
    opts={role:{**student_config.backend_options['student'],'model':str(path)}}
    cfg=distillation_config(student_config,**opts)
    e=create_episode(cfg,90,'knowledge')
    assert (e.teacher is not e.engine)==separate
    assert e.step({'op':'train','steps':1,'lr':.001})['valid']
    other=e.clone()
    assert e.step({'op':'distill','ids':[0,1]})['valid']
    assert e.teacher_tokens>0 and len(e.dataset)==len(other.dataset)+2
    assert e.finish()['final_query']==other.finish()['final_query']
    identity=student_runtime_config({'meta_env':asdict(cfg)})['student_runtime_identity']
    assert identity['distillation_teacher']==e.teacher.fingerprint


def curriculum_config(cfg):
    return replace(cfg,families=('knowledge_chain',),feedback_size=4,query_size=4,gradient_budget=4,
                   backend_options={**cfg.backend_options,'closed_book':True,'fact_count':4,'curriculum':True})


def test_curriculum_transfer_and_frozen_feedback(student_config):
    from weight_space_env.meta.trials import trial_observation
    e=create_episode(curriculum_config(student_config),33)
    obs=e.snapshot()
    assert obs['selected_ids']==[0,1]
    bank=obs['curriculum']['practice_ids']
    assert len(bank['direct'])==len(bank['two_hop'])==4
    for fact in e.task.public_facts[:4]:
        owner=fact['entity']
        held_out=any(owner in r['input'] for r in e.task.query)
        assert held_out!=any(owner in r['input'] for r in e.task.feedback)
        rows=[r for r in e.dataset if owner in r['input']]
        assert any(r['output']==fact['value'] for r in rows)
        assert any(r['output'].isdigit() for r in rows)!=held_out
        if held_out:
            assert any(fact['value'] in r['input'] for r in e.dataset if r['origin']=='practice')
    assert all(r['input'] not in json.dumps(obs) for r in e.task.query+e.task.feedback)
    assert e.step({'op':'train','ids':bank['direct'],'lr':.001})['valid']
    frozen=trial_observation(e,TrialConfig(feedback_mode='frozen'),0,'')
    assert frozen['feedback']==obs['feedback']==frozen['recent_history'][-1]['feedback']
    assert e.feedback['groups']!=obs['feedback']['groups']
    assert e.step({'op':'reset'})['valid']
    assert e.practice_usage=={'direct':4,'two_hop':0}
    assert e.feedback==obs['feedback']


def test_curriculum_schedules_match_compute(student_config):
    from weight_space_env.meta.llm_baselines import CURRICULUM_BASELINES
    e=create_episode(curriculum_config(student_config),34)
    schedules={}
    tokens=set()
    for name in CURRICULUM_BASELINES:
        branch=e.clone()
        policy=llm_baseline(name)
        schedule=[]
        while not branch.done:
            action=policy(branch.snapshot())['action']
            if action['op']=='train':
                schedule.append(branch.dataset[action['ids'][0]]['skill'])
            assert branch.step(action)['valid']
        assert branch.practice_usage=={'direct':8,'two_hop':8}
        assert branch.finish()['backend_usage']['practice_direct_examples']==8
        schedules[name]=schedule
        tokens.add(branch.training_tokens)
    assert len(tokens)==1
    assert schedules['easy_first']==['direct','direct','two_hop','two_hop']
    assert schedules['interleaved']==['direct','two_hop']*2
    for skill in e.practice:
        obs=e.snapshot()
        obs['feedback']['groups'][skill]['content_loss']=100.
        assert llm_baseline('weakest_first')(obs)['action']['ids']==e.practice[skill]
    assert e.gradient_steps==0
    assert llm_teacher_plan(e)['plan']


def test_curriculum_validates_task(student_config):
    cfg=curriculum_config(student_config)
    with pytest.raises(ValueError,match='curriculum'):
        create_episode(cfg,1,'knowledge')
    with pytest.raises(ValueError,match='fact_count'):
        create_episode(replace(cfg,query_size=6),1)


def rule_config(cfg):
    return replace(cfg,gradient_budget=4,backend_options={**cfg.backend_options,'optimizer_rules':True})


def test_lora_rule_state_continuity_and_switch(student_config):
    from weight_space_env.meta.optimizer_rules import DEFAULT_RULE
    cfg=rule_config(student_config)
    e=create_episode(cfg,101,'knowledge')
    action={'op':'train','lr':.001,'optimizer':'rule','rule':DEFAULT_RULE}
    whole=e.clone()
    assert whole.step({**action,'steps':2})['valid']
    assert e.step(action)['valid']
    saved=e.clone()
    assert e.step(action)['valid']
    for name,value in whole.state['adapter'].items():
        torch.testing.assert_close(value,e.state['adapter'][name])
    for key,beta in [('momentum',.8),('rms',.95)]:
        mean,mass=e.state['optimizer'][key]
        assert mean.dtype==torch.float32 and mass.ndim==0
        assert mass.item()==pytest.approx(1-beta**2)
        assert saved.state['optimizer'][key][1].item()==pytest.approx(1-beta)
    assert e.snapshot()['diagnostics']['adapter_update_norm']>0
    assert e.step({'op':'train','optimizer':'adamw'})['valid']
    assert e.step(action)['valid']
    assert e.state['optimizer']['momentum'][1].item()==pytest.approx(.2)
    assert e.step({'op':'reset'})['valid'] and e.state['optimizer'] is None
    assert e.finish()['backend_usage']['rule_steps']==3


def test_lora_rule_validation_and_parity(student_config):
    cfg=rule_config(student_config)
    e=create_episode(cfg,102,'knowledge')
    action=e.snapshot()['actions']['optimizer_rule']['example']
    assert not create_episode(student_config,102,'knowledge').step(action)['valid']
    for bad in ({'rule':[]},{'optimizer':'adamw'},{'rule':[{'op':'sign'}]*2}):
        assert not e.step({**action,**bad})['valid']
    assert e.gradient_steps==0 and e.training_tokens==0
    sgd=e.clone()
    assert e.step({**action,'rule':[{'op':'momentum','beta':0.}]})['valid']
    assert sgd.step({'op':'train','optimizer':'sgd','lr':action['lr']})['valid']
    for key,t in e.state['adapter'].items():
        torch.testing.assert_close(t,sgd.state['adapter'][key])


def test_rule_discovery_never_calls_query(student_config,monkeypatch):
    from weight_space_env.meta.llm_session import LLMStudentEpisode
    from weight_space_env.meta.rule_search import discover,rule_policy
    monkeypatch.setattr(LLMStudentEpisode,'finish',lambda *args:pytest.fail('private query access'))
    cfg=replace(rule_config(student_config),families=('knowledge',),gradient_budget=2)
    with pytest.raises(ValueError,match='train split'):
        discover(replace(cfg,split='test_id'),2)
    report=discover(cfg,2)
    fit,audit=report['records']
    assert fit['seed']!=audit['seed'] and audit['phase']=='audit'
    selected=report['selected']
    assert report['fit_gain'][selected]==max(report['fit_gain'])
    assert set(audit['relative_feedback_gain'])=={'adamw',str(selected)}
    assert len(fit['relative_feedback_gain'])==10
    assert rule_policy(json.loads(json.dumps(report['recipe'])))
    with pytest.raises(ValueError):
        rule_policy({'rule':[{'op':'eval'}],'lr':.001})


def test_evolution_archive_rank_search_and_audit(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.llm_session import LLMStudentEpisode
    from weight_space_env.meta.rule_search import discover
    monkeypatch.setattr(LLMStudentEpisode,'finish',lambda *args:pytest.fail('private query access'))
    cfg=replace(rule_config(student_config),families=('knowledge',),gradient_budget=1)
    archive=tmp_path/'search.db'
    first=discover(cfg,2,archive_path=archive,generations=2,ranks=[2,4])
    assert first['recalled']==[] and first['archive_id']==1
    assert len(first['rank_searches'])==2 and len(first['candidates'])==15
    assert first['total_gradient_steps']==2*16+2
    for rank,row in zip([2,4],first['rank_searches']):
        assert row['student']['rank']==rank and row['student']['alpha']==2*rank
        old,new=row['generations']
        assert old['best']<=new['best']
        assert all(edit['parent'] in old['elites'] for edit in new['edits'])
    assert max(first['fit_gain'])==max(max(r['fit_gain']) for r in first['rank_searches'])
    second=discover(cfg,2,archive_path=archive)
    assert second['seed_start']==first['next_seed']
    assert len(second['recalled'])==3 and second['archive_id']==2
    for origin in second['recalled']:
        idx=origin['candidate']
        assert origin['search']==1 and second['candidates'][idx] in first['candidates']
        assert str(idx) in second['records'][0]['relative_feedback_gain']
    assert set(second['records'][-1]['relative_feedback_gain'])=={'adamw',str(second['selected'])}
    assert cfg.backend_options['student']['rank']==2


def test_evolution_invalid_search_parameters(student_config):
    from weight_space_env.meta.rule_search import discover
    for options in ({'generations':0},{'ranks':[2,2]},{'ranks':[True]},{'ranks':[]},
                    {'seed_rules':[{'lr':.001,'rule':[{'op':'bad'}]}]}):
        with pytest.raises(ValueError):
            discover(rule_config(student_config),**options)


def research_config(cfg):
    return replace(rule_config(cfg),families=('knowledge',),
                   allowed_ops=(*cfg.allowed_ops,'experiment','recall','adopt'))


def test_research_matched_budgets_and_adoption(student_config):
    from weight_space_env.meta.optimizer_rules import DEFAULT_RULE
    cfg=research_config(student_config)
    e=create_episode(cfg,77)
    other=e.clone()
    action={'op':'experiment','rule':DEFAULT_RULE,'prediction':'rule','steps':2,'lr':.001}
    for bad in ({'steps':3},{'prediction':'bad'},{'rule':[]},{'score':1}):
        assert not e.step({**action,**bad})['valid']
    assert e.gradient_steps==e.training_tokens==0
    assert e.step(action)['valid']
    assert e.feedback==other.feedback and e.state['optimizer'] is None
    assert other.step({'op':'train','lr':.001,'steps':2,'optimizer':'rule','rule':DEFAULT_RULE})['valid']
    assert e.gradient_steps==4 and e.training_tokens==2*other.training_tokens
    assert e.gradient_examples==2*other.gradient_examples and e.feedback_evaluations==3
    assert e.snapshot()['research']['pending']['losses']['rule']==other.feedback['content_loss']
    assert e.step({'op':'adopt','arm':'rule','publish':True})['valid']
    assert e.feedback==other.feedback and e.gradient_steps==4
    for name,value in other.state['adapter'].items():
        torch.testing.assert_close(e.state['adapter'][name],value)
    assert e.finish()['final_query']==other.finish()['final_query']
    assert len(e.finish()['train_findings'])==1


def test_research_trial_isolation_and_frozen_feedback(student_config):
    from weight_space_env.meta.research import merge_findings,with_memory
    from weight_space_env.meta.trials import trial_observation
    cfg=research_config(student_config)
    prototype=create_episode(cfg,22)
    options=TrialConfig(episodes=2)
    result=run_trial(prototype,llm_baseline('research_lora'),options)
    assert result['backend_usage']['experiments']==1
    assert result['backend_usage']['adoptions']==1
    assert not prototype.research.findings
    memory=merge_findings([], [result,result])
    assert len(memory)==1 and set(memory[0])=={'family','student','task_id','rule','lr','steps','delta_ppm'}
    assert run_trial(prototype,llm_baseline('research_lora'),options)['backend_usage']['experiments']==1
    test=create_episode(replace(with_memory(cfg,memory),split='test_id'),99)
    evaluation=run_trial(test,llm_baseline('research_lora'),options)
    assert all('train_findings' not in episode for episode in evaluation['episodes'])
    assert test.step({'op':'recall'})['valid']
    assert test.snapshot()['research']['recalled'][0]['same_student']
    assert not test.step({'op':'recall'})['valid']
    assert test.step({'op':'experiment','rule':memory[0]['rule'],'prediction':'adamw'})['valid']
    masked=trial_observation(test,replace(options,feedback_mode='frozen',storage_mode='disabled'),0,'')
    assert masked['research']['recalled']==[]
    assert not {'losses','delta_ppm'}.intersection(masked['research']['pending'])
    assert test.step({'op':'reset'})['valid']
    assert not test.step({'op':'adopt','arm':'rule'})['valid']
    assert test.gradient_steps==2


def test_research_sft_handoff_and_storage_ablation(student_config):
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=research_config(student_config)
    opts=TrialConfig(episodes=2)
    rows=list(interactive_sft_rows(cfg,opts,2))
    observations=[json.loads(row['prompt'][-1]['content']) for row in rows]
    assert any(o['research']['pending'] for o in observations)
    assert any(o['research']['recalled'] for o in observations)
    blocked=run_trial(create_episode(cfg,72),llm_baseline('research_lora'),replace(opts,storage_mode='disabled'))
    assert blocked['backend_usage']['experiments']==2
    assert blocked['backend_usage']['publications']==0


def test_sft_reserves_student_device(student_config):
    from weight_space_env.meta.interactive_training import reserve_student_gpu
    class Args:
        _n_gpu=2

        @property
        def n_gpu(self):
            return self._n_gpu
    args=Args()
    reserve_student_gpu(args,student_config)
    assert args.n_gpu==2
    gpu=replace(student_config,backend_options={'student':{'device':'cuda:1'}})
    reserve_student_gpu(args,gpu)
    assert args.n_gpu==1


def test_archive_limits_preserve_handoff_and_task_identity(student_config,tmp_path):
    from weight_space_env.meta.research import merge_findings,with_memory
    from weight_space_env.meta.ablations import run_suite
    cfg=research_config(student_config)
    factory=lambda:llm_baseline('research_lora')
    opts=TrialConfig(episodes=2)
    notebook=merge_findings([], [run_trial(create_episode(cfg,i),factory(),opts) for i in range(3)])
    assert len(notebook)==3
    report=run_suite(with_memory(cfg,notebook),opts,factory,tmp_path,cases=2,
                     selected=['no_archive','archive_1','archive_2','no_storage'])
    for variant,reads in [('reference',5),('no_archive',0),('archive_1',2),('archive_2',4),('no_storage',0)]:
        metrics=report['runs'][variant]['scorecard']['test_id']['metrics']
        assert metrics['archive_reads']['macro_mean']==reads
        assert metrics['research_experiments']['macro_mean']==(2 if variant=='no_storage' else 1)
    assert report['comparisons']['no_storage']['affected_backend']['cases']==2
    assert report['comparisons']['no_archive']['balanced']['by_split']['test_id']['metrics']['archive_exposed']['macro_mean']==1
    for limit in (-1,True,4):
        with pytest.raises(ValueError):
            TrialConfig(archive_limit=limit)


def test_dynamic_research_operations_and_feedback(student_config):
    cfg=research_config(student_config)
    agent=create_episode(cfg,99)
    first=agent.snapshot()
    assert "adopt" not in first["actions"]["allowed"] and "adopt" not in first["actions"]
    assert not agent.step({"op":"adopt","arm":"rule"})["valid"]
    assert "pending" in agent.snapshot()["decision"]["previous_error"]
    assert agent.step({"op":"recall"})["valid"]
    assert "recall" not in agent.snapshot()["decision"]["choose_one"]
    assert agent.step({"op":"experiment","prediction":"rule","rule":[{"op":"sign"}],"steps":2})["valid"]
    assert "adopt" in agent.snapshot()["decision"]["choose_one"]
    assert "experiment" not in agent.snapshot()["actions"]
    assert agent.snapshot()["research"]["pending"]["winner"] in ("adamw","rule","tie")
    from weight_space_env.meta.trials import trial_observation
    masked=trial_observation(agent,TrialConfig(feedback_mode="frozen"),0,"")
    assert "winner" not in masked["research"]["pending"]


def test_research_diverse_exploration(student_config,tmp_path):
    from weight_space_env.meta.ablations import run_suite
    from weight_space_env.meta.research import merge_findings,with_memory
    factory=lambda:llm_baseline('explore_lora')
    cfg=research_config(student_config)
    opts=TrialConfig(episodes=1)
    notebook=[]
    for seed in range(2):
        result=run_trial(create_episode(with_memory(cfg,notebook),seed),factory(),opts)
        notebook=merge_findings(notebook,[result])
    assert notebook[0]['rule']!=notebook[1]['rule']
    report=run_suite(with_memory(cfg,notebook),opts,factory,tmp_path,cases=2,selected=['no_archive'])
    assert report['comparisons']['no_archive']['action_effect']['test_id']=={
        'cases':2,'exposed':2,'changed_after_exposure':2}


def test_rotate_scores_preserves_rules_and_memory(student_config):
    from weight_space_env.meta.research import with_memory,merge_findings
    cfg=research_config(student_config)
    pilot=TrialConfig(episodes=1)
    memory=[]
    for seed in range(3):
        case=create_episode(with_memory(cfg,memory),seed)
        memory=merge_findings(memory,[run_trial(case,llm_baseline('explore_lora'),pilot)])
    for i,row in enumerate(memory):
        row['delta_ppm']=i
    e=create_episode(with_memory(cfg,memory),77)
    e.research.configure(replace(pilot,rotate_archive_scores=True),[])
    assert e.step({'op':'recall'})['valid']
    seen=e.snapshot()['research']['recalled']
    assert [r['rule'] for r in seen]==[r['rule'] for r in reversed(memory)]
    assert [r['delta_ppm'] for r in seen]==[1,0,2]
    assert [r['delta_ppm'] for r in memory]==[0,1,2]


def blind_config(cfg):
    return replace(rule_config(cfg),allowed_ops=('choose',),action_budget=1,gradient_budget=4)


def test_blind_choice_budget_isolation_and_controls(student_config,monkeypatch):
    cfg=blind_config(student_config)
    prototype=create_episode(cfg,99,'knowledge')
    assert prototype.gradient_steps==4 and prototype.rule_steps==2
    assert prototype.gradient_examples==4*len(prototype.selected)
    assert prototype.initialization_usage['training_tokens']==prototype.training_tokens
    assert prototype.feedback_evaluations==3 and prototype.state['optimizer'] is None
    original=prototype.snapshot()
    assert set(original)=={'kind','task','description','done','feedback','actions','comparison'}
    assert not any(word in json.dumps(original).lower() for word in ('adamw','winner','query','momentum'))
    assert original['comparison']['loss_millionths']['A']!=original['comparison']['loss_millionths']['B']
    monkeypatch.setattr(prototype.engine,'train',lambda *a,**kw:pytest.fail("Unexpected repeated gradient work"))
    results={}
    for mode in ('live','hidden','swap_measurements','reverse_slots'):
        results[mode]=run_trial(prototype,llm_baseline('lower_loss'),TrialConfig(episodes=1,choice_mode=mode))
        assert results[mode]['gradient_steps']==4
    live=results['live']['episodes'][0]
    assert results['live']['lower_loss_choice']==results['reverse_slots']['lower_loss_choice']==1
    assert results['swap_measurements']['lower_loss_choice']==0
    assert live['final_query']==results['reverse_slots']['episodes'][0]['final_query']
    assert live['choice_metrics']['chose_a']!=results['reverse_slots']['episodes'][0]['choice_metrics']['chose_a']
    assert results['hidden']['episodes'][0]['choice_metrics']['chose_a']==1
    assert prototype.snapshot()==original
    for action in ({'op':'train'},{'op':'choose','slot':'C'},{'op':'choose','slot':'A','extra':0}):
        other=prototype.clone()
        assert not other.step(action)['valid'] and other.done
        assert other.finish()['choice_metrics']['valid_choice']==0


def test_blind_choice_sft_and_ablation(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.ablations import run_suite
    from weight_space_env.meta.llm_session import LLMStudentEpisode
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=blind_config(student_config)
    opts=TrialConfig(episodes=1,memory_chars=0)
    with monkeypatch.context() as m:
        m.setattr(LLMStudentEpisode,'finish',lambda *args:pytest.fail("No query for teacher"))
        rows=list(interactive_sft_rows(cfg,opts,2))
    assert len(rows)==2
    for row in rows:
        obs=json.loads(row['prompt'][-1]['content'])
        choice=json.loads(row['completion'][0]['content'])['action']['slot']
        scores=obs['comparison']['loss_millionths']
        assert scores[choice]==min(scores.values())
    calls=[]
    train=LLMStudentEpisode._train
    def counted_train(self,action):
        calls.append(action["optimizer"])
        return train(self,action)
    monkeypatch.setattr(LLMStudentEpisode,"_train",counted_train)
    report=run_suite(cfg,opts,lambda:llm_baseline("lower_loss"),tmp_path,cases=4,
                     selected=['hidden','reverse_slots','swap_measurements'])
    tests=report['comparisons']
    assert report["shared_student_initialization"] and calls==["adamw","rule"]*4
    switched=tests['reverse_slots']['decisions']['test_id']
    assert switched['slot_switches']==switched['valid_non_tied_pairs']>0
    assert switched['optimizer_switches']==0
    assert tests['swap_measurements']['decisions']['test_id']['optimizer_switches']==switched['slot_switches']


def test_blind_choice_rejects_bad_budgets(student_config):
    cfg=blind_config(student_config)
    for opts in ({'gradient_budget':3},{'action_budget':2},{'example_budget':1},
                 {'allowed_ops':('choose','train')},{'backend_options':{**cfg.backend_options,'training_token_budget':2}}):
        with pytest.raises(ValueError):
            create_episode(replace(cfg,**opts),0)


def test_blind_choice_mirrored_sft_and_delta(student_config):
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    from weight_space_env.meta.trials import trial_observation
    from weight_space_env.meta.ablations import variants
    cfg=blind_config(student_config)
    cfg=replace(cfg,backend_options={**cfg.backend_options,"choice_show_delta":True,"choice_mirror_sft":True})
    opts=TrialConfig(episodes=1,memory_chars=0)
    assert 'raw' in variants(cfg,opts)
    rows=list(interactive_sft_rows(cfg,opts,1))
    assert len(rows)==2
    a,b=[json.loads(r['prompt'][-1]['content'])['comparison'] for r in rows]
    assert int(a['A_minus_B'])==-int(b['A_minus_B'])!=0
    assert a['loss_millionths']['A']==b['loss_millionths']['B']
    assert {json.loads(r['completion'][0]['content'])['action']['slot'] for r in rows}=={'A','B'}
    e=create_episode(cfg,99,'knowledge')
    assert llm_teacher_plan(e)['plan']==[llm_baseline('lower_loss')(e.snapshot())['action']]
    assert trial_observation(e,replace(opts,feedback_mode='frozen'),0,'')['comparison']['A_minus_B'] is None
    e.choice.mode='raw'
    assert 'A_minus_B' not in e.snapshot()['comparison']
    hidden=list(interactive_sft_rows(cfg,replace(opts,choice_mode='hidden'),1))
    assert len(hidden)==1
    comparison=json.loads(hidden[0]['prompt'][-1]['content'])['comparison']
    assert comparison['A_minus_B'] is None and comparison['loss_millionths']=={'A':None,'B':None}


def search_config(cfg):
    return replace(rule_config(cfg),allowed_ops=('propose','commit'),action_budget=3,gradient_budget=6)


def test_adaptive_search_cache_budget_and_origin(student_config,monkeypatch):
    cfg=search_config(student_config)
    prototype=create_episode(cfg,121,'knowledge')
    assert prototype.gradient_steps==2
    assert prototype.initialization_usage['gradient_steps']==2
    before=prototype.snapshot()
    calls=[]
    train=prototype.engine.train
    def counted(state,*args,**kwargs):
        assert state['optimizer'] is None
        for name,value in prototype.state['adapter'].items():
            torch.testing.assert_close(state['adapter'][name],value)
        calls.append(True)
        return train(state,*args,**kwargs)
    monkeypatch.setattr(prototype.engine,'train',counted)
    action={'op':'propose','method':'custom','rule':[{'op':'sign'}],'rate':300}
    second={'op':'propose','method':'rms','rate':100}
    episodes=[prototype.clone(),prototype.clone()]
    for e in episodes:
        assert e.step(action)['valid'] and e.step(second)['valid']
        assert e.gradient_steps==6 and e.rule_steps==4 and e.feedback==e.initial_feedback
        assert e.step({'op':'commit','id':1})['valid'] and e.done
        assert round(e.feedback['content_loss']*1e6)==e.search.rows[1]['loss']
        assert e.finish()['search']['selected']==1
    assert len(calls)==2 and episodes[1].search.cache_hits==2
    assert episodes[0].total_cost==pytest.approx(episodes[1].total_cost)
    assert episodes[0].training_tokens==episodes[1].training_tokens
    assert prototype.snapshot()==before
    assert not prototype.clone().step({'op':'commit','id':0})['valid']
    for bad in (dict(action,rate=True),dict(action,rule=[]),dict(action,method='oops'),dict(action,extra=1)):
        assert not prototype.clone().step(bad)['valid']
    e=prototype.clone()
    assert e.step(action)['valid']
    assert not e.step(action)['valid'] and not e.step(second)['valid']
    assert e.finish()['search']['metrics']['search_committed']==0


def test_adaptive_search_interventions_and_teacher(student_config,tmp_path,monkeypatch):
    from weight_space_env.meta.ablations import run_suite
    from weight_space_env.meta.llm_session import LLMStudentEpisode
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg=search_config(student_config)
    opts=TrialConfig(episodes=1,memory_chars=0)
    with monkeypatch.context() as m:
        m.setattr(LLMStudentEpisode,'finish',lambda *args:pytest.fail("Teacher accessed query"))
        rows=list(interactive_sft_rows(cfg,opts,1))
    assert len(rows)==3
    assert [json.loads(r['completion'][0]['content'])['action']['op'] for r in rows]==['propose','propose','commit']
    e=create_episode(cfg,101,'knowledge')
    assert len(llm_teacher_plan(e)['plan'])==3
    seen={}
    for mode in ('live','no_probe','flip_probe'):
        seen[mode]=[]
        def policy(obs):
            seen[mode].append(obs['candidates'])
            return llm_baseline('fixed_search')(obs)
        result=run_trial(e,policy,replace(opts,search_mode=mode))
        assert result['search_best_selected']==1 and result['gradient_steps']==6
    assert seen['live'][0]==seen['no_probe'][0]==seen['flip_probe'][0]
    assert seen['live'][2]==seen['no_probe'][2]==seen['flip_probe'][2]
    assert all(r['loss'] is None and r['gain'] is None for r in seen['no_probe'][1])
    assert seen['live'][1][1]['gain']==-seen['flip_probe'][1][1]['gain']
    report=run_suite(cfg,opts,lambda:llm_baseline("adaptive_search"),tmp_path,cases=4,
                     selected=['flip_probe','no_probe'])
    pairs=report['comparisons']['flip_probe']['search_effect']['test_id']
    assert pairs['matched_first']==pairs['both_committed']==4
    assert pairs['changed_followup']>0


def test_search_rejects_bad_config(student_config):
    cfg=search_config(student_config)
    for kwargs in (dict(action_budget=2),dict(gradient_budget=5),dict(example_budget=1),
                   dict(allowed_ops=('commit',)),dict(backend_options={**cfg.backend_options,'optimizer_rules':False})):
        with pytest.raises(ValueError):
            create_episode(replace(cfg,**kwargs),98)


def test_search_fixed_high_rate_and_frozen_feedback(student_config):
    from weight_space_env.meta.trials import trial_observation
    from weight_space_env.meta.optimizer_rules import DEFAULT_RULE
    cfg=search_config(student_config)
    e=create_episode(cfg,117,'knowledge')
    opts=TrialConfig(episodes=1,feedback_mode="frozen")
    for rate in (200,400):
        obs=trial_observation(e,opts,0,"")
        assert all(r["loss"] is None and r["gain"] is None for r in obs["candidates"])
        action=llm_baseline("fixed_high_rate")(obs)["action"]
        assert action=={"op":"propose","method":"rms","rate":rate}
        if rate==400:
            assert not e.clone().step(dict(action,method="custom",rule=DEFAULT_RULE,rate=200))["valid"]
        assert e.step(action)["valid"]
    obs=trial_observation(e,opts,0,"")
    assert all(r["loss"] is None for r in obs["candidates"])


def test_paired_search_sft_uses_only_real_commit_feedback(student_config,monkeypatch):
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    from weight_space_env.meta.llm_session import LLMStudentEpisode
    cfg=search_config(student_config)
    cfg=replace(cfg,backend_options={**cfg.backend_options,"search_pair_sft":True})
    train=LLMStudentEpisode._train
    calls=[]
    def counted(self,action):
        calls.append(action)
        return train(self,action)
    monkeypatch.setattr(LLMStudentEpisode,"_train",counted)
    rows=list(interactive_sft_rows(cfg,TrialConfig(episodes=1,memory_chars=0),1))
    assert len(calls)==3 and len(rows)==4
    obs=[json.loads(r['prompt'][-1]['content']) for r in rows]
    labels=[json.loads(r['completion'][0]['content'])['action'] for r in rows]
    assert int(obs[1]['last_gain'])==-int(obs[2]['last_gain'])!=0
    assert {labels[1]['method'],labels[2]['method']}=={'rms','sign'}
    assert obs[1]['candidates']==obs[3]['candidates'][:2]
    assert obs[3]['candidates'][2]['method']==labels[1]['method']
    assert {'method':'rms','rate':200} not in obs[1]['actions']['unused_examples']
    assert labels[3]['id']==min(obs[3]['candidates'],key=lambda x:x['loss'])['id']


def test_scale_search_matches_tasks_and_keeps_engine_immutable(student_config):
    cfg=search_config(student_config)
    def make(scales):
        opts={**cfg.backend_options,'search_init_scales':scales}
        return create_episode(replace(cfg,backend_options=opts),93,'knowledge')
    small,normal=make([.25]),make([1.])
    assert small.task==normal.task and small.initial_feedback==normal.initial_feedback
    assert small.fingerprint!=normal.fingerprint
    assert small.engine is normal.engine
    assert small.search.cache is not normal.search.cache
    assert small.search_scale==.25
    assert make([.25,1.]).search_scale==make([.25,1.]).search_scale
    for name,value in normal.state['adapter'].items():
        torch.testing.assert_close(value,normal.engine.initial[name])
        torch.testing.assert_close(small.state['adapter'][name],value*.25 if '.lora_A.' in name else value)
    obs=small.snapshot()
    assert "init_scale" not in json.dumps(obs)
    assert obs['actions']['probe_rate']==1600
    assert small.step(llm_baseline('adaptive_search')(obs)['action'])['valid']
    for mode,expected in [('fixed_search',800),('fixed_high_rate',2400)]:
        assert llm_baseline(mode)(small.snapshot())['action']['rate']==expected
    for scales in ([],[True],[0],[1,1.0],[17],['a']):
        with pytest.raises(ValueError,match='search_init_scales'):
            make(scales)


def test_scale_search_paired_report(student_config,tmp_path):
    from scripts.scale_search import evaluate,summarize
    cfg=search_config(student_config)
    cfg=replace(cfg,backend_options={**cfg.backend_options,'search_init_scales':[.25,1.]})
    config={'meta_env':asdict(cfg),'trial':{'episodes':1,'memory_chars':0}}
    folder=tmp_path/'evaluation'
    result=evaluate(config,1,'validation',4321,folder,lambda:llm_baseline('adaptive_search'))
    assert result['tasks']==1 and result['cases']==2
    assert not any(result['invalid_actions'].values())
    assert result['headroom_over_fixed']>=0.
    rows=list(map(json.loads,(folder/'cases.jsonl').read_text().splitlines()))
    for r in rows:
        assert all(v['steps']==6 for v in r['runs'].values())
        for rate in (800,1600,2400):
            run=r['runs'][f'always_{rate}']
            assert run['candidates'][run['selected']]['rate']==rate
    rows[0]['task_digest']='different'
    with pytest.raises(ValueError,match='Unmatched'):
        summarize(rows,[.25,1.])


def test_scale_summary_compares_task_pairs_and_respects_ties():
    from scripts.scale_search import summarize
    def case(seed,scale,a,b):
        values={'always_800':a,'always_1600':b,'always_2400':0,'keep_adamw':0,
                'fixed_search':max(a,b),'fixed_high_rate':b,'adaptive_search':a}
        return {'seed':seed,'task_digest':str(seed),'scale':scale,
                'runs':{k:{'return':v,'invalid':0} for k,v in values.items()}}
    rows=[case(0,.25,1,0),case(0,1,0,1),case(1,.25,1,1),case(1,1,0,1)]
    s=summarize(rows,[.25,1])
    assert s['best_constant']=='always_1600'
    assert s['tasks_with_different_rate_winners']==1
    assert s['paired_tasks_better']==s['paired_tasks_tied']==1
    assert s['feedback_selection_minus_constant']==.25
