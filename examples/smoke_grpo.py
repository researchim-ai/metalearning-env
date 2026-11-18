"""Offline CPU integration test: tiny random causal LM + real PEFT and TRL.

No external model downloads. This checks the training pipeline, not capability:
random text is normally invalid JSON and produces zero group advantage.
"""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from weight_space_env import EnvConfig
from weight_space_env.grpo import train
from weight_space_env.language import dataset_rows

torch.set_num_threads(1)
root = Path("runs/smoke")
base = root/"base"
base.mkdir(parents=True, exist_ok=True)
rows = list(dataset_rows(EnvConfig(tasks=("bandit",), rollouts=2, inner_horizon=2), 8))
tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.train_from_iterator([m["content"] for row in rows for m in row["prompt"]],
    trainers.BpeTrainer(vocab_size=512, special_tokens=["<pad>", "<eos>", "<unk>", "<system>", "<user>", "<assistant>"]))
fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
fast.chat_template = "{% for message in messages %}{{ '<' + message['role'] + '>' + message['content'] + '<eos>' }}{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"
fast.save_pretrained(base)
model = GPT2LMHeadModel(GPT2Config(vocab_size=len(fast), n_positions=4096, n_embd=32,
                                  n_layer=1, n_head=2, pad_token_id=fast.pad_token_id,
                                  eos_token_id=fast.eos_token_id, bos_token_id=fast.eos_token_id))
model.save_pretrained(base)
config = dict(model=str(base), multimodal_model=False, qlora=False, bf16=False, use_cpu=True,
              lora_rank=2, lora_alpha=4, target_modules="all-linear", per_device_batch_size=2,
              gradient_accumulation_steps=1, num_generations=2, max_prompt_tokens=3072,
              max_completion_length=16, max_steps=1, save_steps=1, dataset_size=4,
              beta=0.01, output_dir=str(root/"grpo"), env=dict(tasks=["bandit"], rollouts=2, inner_horizon=2))
(root/"config.json").write_text(json.dumps(config, indent=2))
train(config)
