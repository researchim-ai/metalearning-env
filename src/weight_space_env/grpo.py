"""LoRA/QLoRA text or vision-language editors trained with TRL GRPO."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch

from .env import EnvConfig
from .language import WeightEditReward, dataset_rows, make_session
from .scenarios import controller_target
from .tasks import score_policies


def load_config(path):
    return json.loads(Path(path).read_text())


def env_config(config):
    return EnvConfig(**{**config.get("env", {}), "device": "cpu", "num_envs": 1})


def prompt_length(processor, row, enable_thinking=False):
    """Count actual tokens, including expanded image tokens, never mapping keys."""
    prompt = row["prompt"]
    if "images" in row:
        from trl.data_utils import prepare_multimodal_messages
        prompt = prepare_multimodal_messages(prompt, row["images"])
    encoded = processor.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
            enable_thinking=enable_thinking, return_dict=True, return_tensors="pt")
    return encoded["input_ids"].shape[-1]


def load_model(config, adapter=None, trainable=True):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    dtype = torch.bfloat16 if config.get("bf16", True) else torch.float32
    multimodal = config.get("multimodal_model", False)
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    kwargs = {"dtype": dtype, "attn_implementation": config.get("attention", "sdpa")}
    if config.get("qlora", False):
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA configuration requires a CUDA GPU")
        from transformers import BitsAndBytesConfig
        kwargs.update(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["visual", "lm_head"]),
            device_map={"": int(os.environ.get("LOCAL_RANK", 0))})
    # Never use device_map='auto' for DDP training.
    model = cls.from_pretrained(config["model"], **kwargs)
    if config.get("qlora", False) and trainable:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False})
    # Text-only trials never need the optional video processor of a VLM.
    use_processor = multimodal and config.get("visual_observations", True)
    processor = (AutoProcessor if use_processor else AutoTokenizer).from_pretrained(config["model"])
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if multimodal and hasattr(processor, "image_processor"):
        # A 256px contact sheet; bound visual token count rather than using native megapixel limits.
        pixels = config.get("image_max_pixels", 65536)
        processor.image_processor.size = {"shortest_edge": min(65536, pixels), "longest_edge": pixels}
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    else:
        target_modules = config.get("target_modules", "all-linear")
        import re
        if isinstance(target_modules, str) and target_modules != "all-linear":
            matched = [n for n, m in model.named_modules() if re.fullmatch(target_modules, n)]
            if not matched:
                raise ValueError("LoRA target regex matched no modules; inspect architecture before training")
        peft = LoraConfig(r=config.get("lora_rank", 16), lora_alpha=config.get("lora_alpha", 32),
                          lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                          target_modules=target_modules)
        model = get_peft_model(model, peft)
    # Dropout must stay off for consistent old/new GRPO likelihoods.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    if trainable and multimodal and any("visual" in n for n in trainable_names):
        raise ValueError("Vision encoder must remain frozen in the supplied 3090 configurations")
    return model, processor


@torch.no_grad()
def teacher_reply(session):
    """Optional cold start: demonstrations of useful edits, before online RL."""
    e = session.env
    target = controller_target(e.layout, e.weights, e.spec, e.context).clamp(
        -e.config.weight_limit, e.config.weight_limit)
    delta = (target-e.weights).clamp(-e.config.edit_scale, e.config.edit_scale)
    indices = delta[0].abs().argsort(descending=True)[:4].tolist()
    selected = torch.zeros_like(delta)
    selected[0, indices] = (delta[0, indices]*1e5).round()/1e5
    delta = selected
    if e.config.suite == "generalization":
        # Offline SFT label generation only: evaluate individual coordinate
        # repairs in one tensor batch. GRPO reward never runs this search.
        single = torch.diag((target-e.weights)[0].clamp(-e.config.edit_scale, e.config.edit_scale))
        alternatives = (torch.cat((delta, single, torch.zeros_like(delta)))*1e5).round()/1e5
        candidates = (e.weights+alternatives).clamp(-e.config.weight_limit, e.config.weight_limit)
        n = len(candidates)
        scores = score_policies(e.layout, candidates, e.task_ids.expand(n), e.spec.expand(n, -1),
            e.probes.expand(n, -1, -1), e.config.inner_horizon, e.context.expand(n, -1))
        cost = e.config.edit_penalty*(candidates-e.weights).square().mean(1)
        best = (scores-e.scores-cost).argmax().item()
        delta = alternatives[best:best+1]
        indices = torch.where(delta[0].abs()>1e-7)[0].tolist()
    candidate = (e.weights+delta).clamp(-e.config.weight_limit, e.config.weight_limit)
    # Do not train on a harmful heuristic edit.
    if (e._score(candidate)-e.scores).item() <= 0:
        return {"updates": []}
    return {"updates": [{"index": i, "delta": round(float(delta[0, i]), 5)}
                         for i in indices if abs(delta[0, i])>1e-7]}


def train(config, stage="grpo", adapter=None, resume=None):
    if config.get("environment") == "meta":
        from .meta.training import train_meta
        return train_meta(config, stage, adapter, resume)
    # Optional heavy dependencies stay out of the environment's hot path.
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    torch.set_num_threads(config.get("cpu_threads", 1))
    set_seed(config.get("seed", 42))
    env = env_config(config)
    if env.split != "train":
        raise ValueError("SFT/GRPO training requires split='train'; evaluation splits are read-only")
    model, processor = load_model(config, adapter)
    model.print_trainable_parameters()
    tokenizer = getattr(processor, "tokenizer", processor)
    rows = list(dataset_rows(env, config.get("dataset_size", 2048), config.get("seed_start", 0),
                             config.get("visual_observations", False), config.get("prefix_steps_max")))
    # Never silently truncate task descriptions or tensor layouts.
    limit = config.get("max_prompt_tokens", 3072)
    for row in rows:
        length = prompt_length(processor, row, config.get("enable_thinking", False))
        if length > limit:
            raise ValueError(f"Prompt has {length} tokens, limit={limit}; raise limit or shrink inner model")
    output = config.get("output_dir", "runs/qwen-grpo")
    common = dict(output_dir=output, learning_rate=config.get("learning_rate", 1e-5),
                  per_device_train_batch_size=config.get("per_device_batch_size", 1),
                  gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
                  max_steps=config.get("max_steps", 500), bf16=config.get("bf16", True),
                  fp16=False, use_cpu=config.get("use_cpu", False),
                  gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                  optim="adamw_torch", logging_steps=1, save_steps=config.get("save_steps", 50),
                  save_total_limit=2, report_to="none", seed=config.get("seed", 42),
                  ddp_find_unused_parameters=False, remove_unused_columns=False)
    if stage == "sft":
        from trl.data_utils import prepare_multimodal_messages
        for row in rows:
            session = make_session(env, row["task_seed"], row["prefix_steps"])
            prompt = row["prompt"]
            if "images" in row:
                prompt = prepare_multimodal_messages(prompt, row["images"])
            row["prompt"] = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True,
                                                          enable_thinking=config.get("enable_thinking", False))
            row["completion"] = json.dumps(teacher_reply(session)) + tokenizer.eos_token
            full_length = len(tokenizer(row["prompt"] + row["completion"])["input_ids"])
            if full_length > limit+config.get("max_completion_length", 256):
                raise ValueError("SFT demonstration would be truncated; increase token budget")
        args = SFTConfig(**{**common, "learning_rate": config.get("sft_learning_rate", 1e-4)},
                         max_length=None if config.get("multimodal_model", False) else
                             limit+config.get("max_completion_length", 256),
                         completion_only_loss=True, packing=False)
        trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                             processing_class=processor)
    else:
        outcome = WeightEditReward(env)

        class OutcomeMetrics(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if state.is_world_process_zero and outcome.last_metrics:
                    path = Path(args.output_dir, "env_metrics.jsonl")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a") as stream:
                        stream.write(json.dumps({"step": state.global_step, **outcome.last_metrics})+"\n")

        args = GRPOConfig(**common, num_generations=config.get("num_generations", 4),
                          max_completion_length=config.get("max_completion_length", 256),
                          temperature=config.get("temperature", 1.0), top_p=1.0, top_k=0,
                          beta=config.get("beta", 0.01), loss_type="dr_grpo",
                          scale_rewards="group", num_iterations=1, use_vllm=False,
                          chat_template_kwargs={"enable_thinking": config.get("enable_thinking", False)},
                          mask_truncated_completions=True)
        trainer = GRPOTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                              processing_class=processor, reward_funcs=outcome, callbacks=[OutcomeMetrics()])
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(output)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(output)
        Path(output, "experiment.json").write_text(json.dumps({**config, "stage": stage,
                    "env": asdict(env), "initial_adapter": adapter}, indent=2))
    return trainer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", choices=("sft", "grpo"), default="grpo")
    p.add_argument("--adapter", help="Continue from SFT/GRPO LoRA weights, using the same base model")
    p.add_argument("--resume", help="TRL checkpoint including optimizer and scheduler state")
    p.add_argument("--output-dir")
    p.add_argument("--max-steps", type=int)
    args = p.parse_args()
    config = load_config(args.config)
    for key in ("output_dir", "max_steps"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    train(config, args.stage, args.adapter, args.resume)


if __name__ == "__main__":
    main()
