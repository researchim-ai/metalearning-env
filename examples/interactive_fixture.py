"""Scripted rollout fixture for optimizer/DDP tests, NOT an on-policy experiment.

Run examples/smoke_meta.py first, then:
python -m torch.distributed.run --standalone --nproc_per_node=2 examples/interactive_fixture.py
Two ranks deliberately have different action counts and returns, testing real
LoRA backward/all-reduce/checkpoint code independently of random-LM JSON skill.
"""
import json
import os
from pathlib import Path

import torch

from weight_space_env.meta.interactive import LanguageSampler, Response, token_logps
from weight_space_env.meta.trials import trial_messages


class ScriptedSampler(LanguageSampler):
    counter = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if int(os.environ.get("WORLD_SIZE",1))>1:
            self.good = int(os.environ.get("RANK",0))==0
        else:
            self.good = ScriptedSampler.counter % 2 == 0
        ScriptedSampler.counter += 1

    @torch.no_grad()
    def __call__(self, observation):
        action = {"op":"train","steps":2,"lr":0.05,"optimizer":"adam"} if self.good else {"op":"stop"}
        text = json.dumps({"action":action,"memory":"Observed feedback; try the next adaptation step."},separators=(",",":"))
        encoded = self.processor.apply_chat_template(trial_messages(observation), tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt")
        completion = self.processor(text+self.processor.eos_token,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        response = Response(dict(encoded),completion,torch.empty(0))
        response.old_logps = token_logps(self.model,response,self.device).detach().cpu()
        self.responses.append(response)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += encoded["input_ids"].shape[-1]
        self.usage["completion_tokens"] += completion.numel()
        return text


if __name__ == "__main__":
    import weight_space_env.meta.interactive_training as module
    module.LanguageSampler = ScriptedSampler
    config = json.loads(Path("runs/smoke-meta/config.json").read_text())
    config.update(algorithm="interactive_grpo",num_generations=4,tasks_per_update=2,max_steps=1,beta=0.01,
                  output_dir="runs/interactive-ddp-fixture",fixture="scripted_not_on_policy",
                  trial=dict(episodes=2,memory_mode="learned",memory_chars=128,history_actions=1,objective="last"))
    config["meta_env"]["families"]=["affine"]
    result=module.train_interactive(config)
    if torch.distributed.is_initialized():
        checks=torch.stack([torch.stack((p.detach().sum(),p.detach().square().sum()))
                            for p in result["model"].parameters() if p.requires_grad]).flatten()
        gathered=[torch.zeros_like(checks) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered,checks)
        assert all(torch.allclose(gathered[0],v,atol=1e-6,rtol=1e-6) for v in gathered)
        if int(os.environ.get("RANK",0))==0:
            print("Scripted fixture: adapter checksums match across ranks; this is not an efficacy experiment.",flush=True)
