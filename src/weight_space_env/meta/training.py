"""Plan-level GRPO/LoRA: optimize adaptation schedules on unseen query examples."""
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .backends import create_episode
from .config import meta_config
from .reward import MetaPlanReward, dataset_rows
from .teachers import teacher_plan


def train_meta(config, stage="grpo", adapter=None, resume=None):
    from .transfer import validate_transfer
    validate_transfer(config,training=True,adapter=resume or adapter)
    if meta_config(config).backend in ("llm_student","mixture","agent","stream_memory","harness","continual_harness") and config.get("algorithm") != "interactive_grpo":
        raise ValueError("LLM student / mixture / agent training requires algorithm=interactive_grpo")
    if config.get("algorithm") == "interactive_grpo":
        from .interactive_training import train_interactive
        return train_interactive(config, stage, adapter, resume)
    cfg = meta_config(config)
    if cfg.split != "train":
        raise ValueError("Meta training requires split='train'")
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from ..grpo import load_model, prompt_length

    torch.set_num_threads(config.get("cpu_threads", 1))
    set_seed(config.get("seed", 42))
    rows = list(dataset_rows(cfg, config.get("dataset_size", 1024), config.get("seed_start", 0),
                             config.get("visual_observations", False)))
    if not rows:
        raise ValueError("Require nonempty training dataset")
    model, processor = load_model(config, adapter)
    tokenizer = getattr(processor, "tokenizer", processor)
    model.print_trainable_parameters()
    limit, completion_limit = config.get("max_prompt_tokens", 4096), config.get("max_completion_length", 512)
    for row in rows:
        if prompt_length(processor, row, config.get("enable_thinking", False)) > limit:
            raise ValueError("Meta prompt exceeds max_prompt_tokens; reduce support/pool/model size or raise limit")
    output = config.get("output_dir", "runs/meta-learning")
    common = dict(output_dir=output, learning_rate=config.get("learning_rate", 1e-5),
        per_device_train_batch_size=config.get("per_device_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        max_steps=config.get("max_steps", 500), bf16=config.get("bf16", True), fp16=False,
        use_cpu=config.get("use_cpu", False), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch", logging_steps=1,
        save_steps=config.get("save_steps", 50), save_total_limit=2, report_to="none",
        seed=config.get("seed", 42), ddp_find_unused_parameters=False, remove_unused_columns=False)
    if stage == "sft":
        from trl.data_utils import prepare_multimodal_messages
        for row in rows:
            episode = create_episode(cfg, row["task_seed"])
            plan = teacher_plan(episode)
            prompt = prepare_multimodal_messages(row["prompt"], row["images"]) if "images" in row else row["prompt"]
            row["prompt"] = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=config.get("enable_thinking", False))
            row["completion"] = json.dumps(plan, separators=(",", ":"))+tokenizer.eos_token
            if len(tokenizer(row["completion"], add_special_tokens=False)["input_ids"])>completion_limit:
                raise ValueError("Teacher plan exceeds completion budget; reduce action budget or raise max_completion_length")
        trainer = SFTTrainer(model=model, args=SFTConfig(
            **{**common, "learning_rate": config.get("sft_learning_rate", 1e-4)},
            max_length=None if config.get("multimodal_model") else limit+completion_limit,
            completion_only_loss=True, packing=False),
            train_dataset=Dataset.from_list(rows), processing_class=processor)
    else:
        reward = MetaPlanReward(cfg)

        class Metrics(TrainerCallback):
            def on_log(self, args, state, control, **kwargs):
                if state.is_world_process_zero and reward.last_metrics:
                    path = Path(args.output_dir, "meta_metrics.jsonl")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a") as stream:
                        stream.write(json.dumps({"step": state.global_step, **reward.last_metrics})+"\n")

        trainer = GRPOTrainer(model=model, args=GRPOConfig(**common,
            num_generations=config.get("num_generations", 4), max_completion_length=completion_limit,
            temperature=config.get("temperature", 1.), top_p=1., top_k=0, beta=config.get("beta", 0.01),
            loss_type="dr_grpo", scale_rewards="group", num_iterations=1, use_vllm=False,
            chat_template_kwargs={"enable_thinking": config.get("enable_thinking", False)},
            mask_truncated_completions=True), reward_funcs=reward,
            train_dataset=Dataset.from_list(rows), processing_class=processor, callbacks=[Metrics()])
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(output)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(output)
        Path(output, "experiment.json").write_text(json.dumps({**config, "stage": stage,
            "meta_env": asdict(cfg), "initial_adapter": adapter, "algorithm": "plan-level GRPO"}, indent=2))
    return trainer
