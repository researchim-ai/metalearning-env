from dataclasses import replace,asdict
import json

import pytest

from weight_space_env.meta.backends import create_episode
from weight_space_env.meta.config import MetaConfig
from weight_space_env.meta.mixture import backend_configs
from weight_space_env.meta.trials import TrialConfig,run_trial
from weight_space_env.meta.trial_evaluation import run,compare,baseline


def config():
    return MetaConfig(backend="mixture",families=("agent/tool_calibration","supervised/affine","policy_repair/reach"),
        action_budget=12,backend_options={"backends":{
            "agent":{"support_size":1,"gradient_budget":0,"example_budget":0,"label_budget":0,
                "allowed_ops":["probe","deploy","reset","stop"],"backend_options":{"probe_budget":8}},
            "supervised":{"action_budget":3,"gradient_budget":8,"support_size":4,
                "allowed_ops":["train","label","stop"],"backend_options":{}},
            "policy_repair":{"action_budget":2,"allowed_ops":["edit","stop"],"backend_options":{}}}})


def test_mixture_dispatch_clone_and_child_resource_caps():
    cfg = config()
    report = run(cfg,TrialConfig(episodes=1),lambda:baseline("multitask_baseline"),cases=3,splits=("validation",))
    assert len(report["records"]) == 3
    for qualified in cfg.families:
        episode = create_episode(replace(cfg,split="test_id"),31,qualified)
        assert episode.config.split == "test_id"
        assert episode.snapshot()["backend"] == qualified.split("/")[0]
        assert episode.snapshot()["task_family"] == qualified
        assert episode.clone().fingerprint == episode.fingerprint
    assert [r["budget_caps"]["actions"] for r in report["records"]] == [12,3,2]
    assert compare(report["records"],report["records"])["meta_return"]["mean_paired_difference"] == 0.


def test_children_cannot_override_splits_or_nest_mixtures():
    cfg = config()
    wrong = {**cfg.backend_options,"backends":{**cfg.backend_options["backends"],"agent":{"split":"train"}}}
    with pytest.raises(ValueError,match="cannot override"):
        backend_configs(replace(cfg,backend_options=wrong,split="test_id"))
    with pytest.raises(ValueError,match="recursive"):
        backend_configs(replace(cfg,families=("mixture/tool_calibration",)))


def test_llm_child_placement_is_checked_before_loading_any_model(monkeypatch):
    from weight_space_env.meta.interactive_training import validate_student_layout
    cfg = MetaConfig(backend="mixture",families=("llm_student/knowledge",),backend_options={"backends":{
        "llm_student":{"allowed_ops":["train","stop"],"backend_options":{"student":{"model":"not-loaded","device":"cpu"}}}}})
    monkeypatch.setenv("WORLD_SIZE","2")
    with pytest.raises(ValueError,match="one controller"):
        validate_student_layout({"meta_env":asdict(cfg),"use_cpu":True})


def test_mixed_sft_covers_multiple_action_contracts_without_query_access():
    from weight_space_env.meta.interactive_training import interactive_sft_rows
    cfg = replace(config(),families=("agent/tool_calibration","supervised/affine"))
    rows = list(interactive_sft_rows(cfg,TrialConfig(episodes=1),2))
    kinds = {json.loads(row["prompt"][-1]["content"])["backend"] for row in rows}
    assert kinds == {"agent","supervised"}
    assert all("query" not in json.loads(row["prompt"][-1]["content"]) for row in rows)


def test_curriculum_cell_budget_changes_reach_the_selected_child():
    from weight_space_env.meta.curriculum import TaskCurriculum
    cfg = config()
    scheduler = TaskCurriculum(cfg,{"cells":[{"name":"small","family":"supervised/affine",
        "overrides":{"action_budget":2,"gradient_budget":2}}]})
    _,family,cell_cfg = scheduler.sample()
    episode = create_episode(cell_cfg,34,family)
    assert episode.config.action_budget == episode.config.gradient_budget == 2


@pytest.mark.parametrize("memory_backend", [False, True])
def test_real_lora_update_collects_mixed_groups_before_one_optimizer_step(tmp_path,monkeypatch,memory_backend):
    pytest.importorskip("transformers")
    import torch
    from examples.smoke_student import tiny_base
    from weight_space_env.meta.agent_baselines import agent_policy
    from weight_space_env.meta.interactive import LanguageSampler,Response,token_logps
    from weight_space_env.meta.trials import trial_messages
    import weight_space_env.meta.interactive_training as module
    controller = tmp_path/"controller"
    controller.mkdir()
    tiny_base(controller)
    class MixedSampler(LanguageSampler):
        counter = 0
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.good = type(self).counter%2 == 0
            type(self).counter += 1
            self.agent = agent_policy()
        @torch.no_grad()
        def __call__(self,obs):
            if not self.good:
                reply = {"action":{"op":"stop"},"memory":""}
            elif obs["backend"] == "stream_memory":
                from weight_space_env.meta.stream_memory import memory_policy
                reply = memory_policy(obs)
            elif obs["backend"] == "agent":
                reply = self.agent(obs)
            else:
                steps = min(2,obs["budgets"]["gradient_steps_remaining"])
                reply = {"action":{"op":"train","steps":steps,"lr":.05,"optimizer":"adam"} if steps else {"op":"stop"},"memory":""}
            encoded = self.processor.apply_chat_template(trial_messages(obs),tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
            tokens = self.processor(json.dumps(reply),add_special_tokens=False,return_tensors="pt")["input_ids"][0]
            response = Response(dict(encoded),tokens,torch.empty(0))
            response.old_logps = token_logps(self.model,response,self.device).detach().cpu()
            self.responses.append(response)
            self.usage["calls"] += 1
            self.usage["completion_tokens"] += tokens.numel()
            return reply
    monkeypatch.setattr(module,"LanguageSampler",MixedSampler)
    cfg = replace(config(),families=("agent/tool_calibration","supervised/affine"))
    if memory_backend:
        from weight_space_env.meta.stream_memory import OPS
        cfg = replace(cfg,families=("stream_memory/delayed_recall","supervised/affine"),
            backend_options={"backends":{**cfg.backend_options["backends"],
                "stream_memory":{"allowed_ops":OPS,"action_budget":16}}})
    root = dict(model=str(controller),multimodal_model=False,use_cpu=True,bf16=False,lora_rank=2,lora_alpha=4,
        target_modules="all-linear",num_generations=2,tasks_per_update=2,max_steps=1,
        learning_rate=1e-4,output_dir=str(tmp_path/"run"),meta_env=asdict(cfg),
        trial=dict(episodes=1,memory_chars=256))
    result = module.train_interactive(root)
    assert result["optimizer_steps"] == 1
    assert {g["backend"] for g in result["metrics"][0]["task_groups"]} == ({"stream_memory","supervised"} if memory_backend else {"agent","supervised"})
    assert any("lora_B" in name and parameter.abs().sum()>0 for name,parameter in result["model"].named_parameters())
