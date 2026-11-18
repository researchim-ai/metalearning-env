"""Offline CPU smoke: a tiny text model, real LoRA SFT, then plan-level GRPO.

Random tiny models do not demonstrate meta-learning ability; this exercises the
complete training integration and hidden-query reward without model downloads.
"""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from weight_space_env.grpo import train
from weight_space_env.meta import MetaConfig
from weight_space_env.meta.reward import dataset_rows

torch.set_num_threads(1)
root = Path("runs/smoke-meta")
base = root/"base"
base.mkdir(parents=True, exist_ok=True)
env = dict(hidden=4, support_size=4, pool_size=4, feedback_size=8, query_size=16,
           action_budget=2, gradient_budget=4, label_budget=2)
rows = list(dataset_rows(MetaConfig(**env), 8))
backend = Tokenizer(models.BPE(unk_token="<unk>"))
backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
backend.decoder = decoders.ByteLevel()
backend.train_from_iterator([m["content"] for r in rows for m in r["prompt"]],
    trainers.BpeTrainer(vocab_size=512, special_tokens=["<pad>", "<eos>", "<unk>", "<system>", "<user>", "<assistant>"]))
tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
tokenizer.chat_template = "{% for message in messages %}{{ '<' + message['role'] + '>' + message['content'] + '<eos>' }}{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"
tokenizer.save_pretrained(base)
model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=4096,
    n_embd=32, n_layer=1, n_head=2, pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.eos_token_id))
model.save_pretrained(base)
config = dict(environment="meta", model=str(base), multimodal_model=False, bf16=False, use_cpu=True,
    lora_rank=2, lora_alpha=4, target_modules="all-linear", per_device_batch_size=2,
    gradient_accumulation_steps=1, num_generations=2, max_prompt_tokens=3072,
    max_completion_length=128, max_steps=1, save_steps=1, dataset_size=4, meta_env=env,
    output_dir=str(root/"sft"))
train(config, stage="sft")
config["output_dir"] = str(root/"grpo")
(root/"config.json").write_text(json.dumps(config, indent=2)+"\n")
train(config, adapter=str(root/"sft"))
