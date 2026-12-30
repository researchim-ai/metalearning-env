"""Offline integration: separate tiny LMs, inner LoRA, controller SFT/GRPO, export.

The forced-response phase is explicitly SCRIPTED and tests optimizer plumbing;
the stochastic phase samples a random tiny LM and does not demonstrate efficacy.
No downloaded weights or GPU are needed.
"""
import argparse
import json
from pathlib import Path

import torch

from weight_space_env.grpo import train
from weight_space_env.meta.backends import create_episode
from weight_space_env.meta.config import meta_config
from weight_space_env.meta.interactive import LanguageSampler,Response,token_logps
from weight_space_env.meta.llm_baselines import llm_baseline
from weight_space_env.meta.trials import TrialConfig,run_trial


def tiny_base(path):
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(["Adapt model with support examples feedback dataset synthesize train stop memory input output",
        "Answer the question concisely. Request What is the code of item_123? 123"],
        trainers.BpeTrainer(vocab_size=384,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<pad>","<eos>","<unk>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token="<pad>",eos_token="<eos>",unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"
    tok.save_pretrained(path)
    torch.manual_seed(19)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_positions=8192,n_embd=16,n_layer=1,n_head=2,
        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.))
    model.save_pretrained(path)


class StudentFixtureSampler(LanguageSampler):
    counter = 0
    baseline = "source_synthesis"

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.policy = llm_baseline(self.baseline if type(self).counter % 2 == 0 else "noop",lr=0.001,steps=1)
        type(self).counter += 1

    @torch.no_grad()
    def __call__(self,observation):
        from weight_space_env.meta.trials import trial_messages
        reply = self.policy(observation)
        encoded = self.processor.apply_chat_template(trial_messages(observation),tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt")
        ids = self.processor(json.dumps(reply),add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        response = Response(encoded,ids,torch.empty(0))
        response.old_logps = token_logps(self.model,response,self.device).detach().cpu()
        self.responses.append(response)
        self.usage["calls"] += 1
        self.usage["completion_tokens"] += ids.numel()
        self.usage["prompt_tokens"] += encoded["input_ids"].numel()
        return reply


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir",default="runs/smoke-student")
    p.add_argument("--research",action="store_true",help="Exercise matched tests and persistent research memory")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(args.output_dir)
    base = root/"base"
    base.mkdir(parents=True,exist_ok=True)
    tiny_base(base)
    cfg = dict(environment="meta",algorithm="interactive_grpo",model=str(base),bf16=False,use_cpu=True,
        target_modules="all-linear",lora_rank=2,lora_alpha=4,num_generations=2,tasks_per_update=2,max_steps=1,save_steps=1,
        dataset_size=1,max_prompt_tokens=6144,max_completion_length=1024,learning_rate=1e-4,
        per_device_batch_size=1,gradient_accumulation_steps=1,cpu_threads=1,output_dir=str(root/"sft"),
        sft_recovery_fraction=.5,trial=dict(episodes=1,memory_chars=128,reward_mode="relative_loss"),
        curriculum=dict(enabled=True,uniform_fraction=.3),meta_env=dict(backend="llm_student",families=["knowledge"],
            support_size=2,pool_size=1,feedback_size=2,query_size=3,action_budget=3,gradient_budget=2,
            example_budget=16,label_budget=1,action_cost=1e-5,gradient_cost=1e-5,
            allowed_ops=["synthesize","select","train","label","context","reset","stop"],
            backend_options=dict(student=dict(model=str(base),device="cpu",bf16=False,rank=2,alpha=4,
                target_modules="all-linear",max_length=1024,context_tokens=768,batch_size=1),
                fact_count=3,synthetic_budget=3,training_token_budget=8192,query_exact_match=True)))
    if args.research:
        cfg.update(max_prompt_tokens=7500,sft_recovery_fraction=0.)
        cfg["meta_env"].update(action_budget=4,gradient_budget=4)
        cfg["meta_env"]["backend_options"]["optimizer_rules"]=True
        cfg["meta_env"]["allowed_ops"].extend(["experiment","adopt","recall"])
        StudentFixtureSampler.baseline="research_lora"
    (root/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    episode = create_episode(meta_config(cfg),0,"knowledge")
    result = run_trial(episode,llm_baseline(StudentFixtureSampler.baseline,lr=0.001,steps=1),TrialConfig(episodes=2))
    assert result["gradient_steps"] > 0 and result["backend_usage"]["training_tokens"] > 0
    (root/"inner-trial.json").write_text(json.dumps(result,indent=2)+"\n")
    episode.step({"op":"train","steps":1,"lr":0.001})
    episode.export(root/"student-adapter")
    train(cfg,stage="sft")
    import weight_space_env.meta.interactive_training as module
    original = module.LanguageSampler
    module.LanguageSampler = StudentFixtureSampler
    try:
        forced = {**cfg,"output_dir":str(root/"scripted-grpo")}
        result = train(forced,adapter=str(root/"sft"))
        assert result["optimizer_steps"] == 1
        resumed = train({**forced,"max_steps":2},resume=str(root/"scripted-grpo"))
        assert resumed["optimizer_steps"] == 2
        if args.research:
            assert result["metrics"][-1]["research_memory_size"]==2
            assert resumed["metrics"][-1]["research_memory_size"]==4
    finally:
        module.LanguageSampler = original
    sampled = {**cfg,"max_completion_length":12,"output_dir":str(root/"stochastic-grpo")}
    train(sampled,adapter=str(root/"sft"))
    print("PASS: real inner LoRA, controller SFT, scripted outer update/resume and stochastic rollouts. No efficacy claim.")


if __name__ == "__main__":
    main()
