"""Evaluate an LLM/VLM editor through repeated text -> edit -> feedback turns."""
import argparse
import json
from pathlib import Path

import torch

from .grpo import env_config, load_config, load_model
from .language import messages
from .protocol import evaluate_case, prepare_case, summarize


def inference_inputs(processor, session, visual=False, enable_thinking=False):
    chat = messages(session, visual)
    if visual:
        from .render import render_observation
        chat[-1]["content"] = [{"type": "image", "image": render_observation(session)},
                                {"type": "text", "text": chat[-1]["content"]}]
    return processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt", enable_thinking=enable_thinking)


@torch.no_grad()
def run(config, adapter=None, episodes=32, seed_start=1000000, private_rollouts=128):
    if episodes < 1 or private_rollouts < 1:
        raise ValueError("episodes and private_rollouts must be positive")
    torch.set_num_threads(config.get("cpu_threads", 1))
    model, processor = load_model(config, adapter, trainable=False)
    if not config.get("qlora", False):
        model.to("cuda" if torch.cuda.is_available() and not config.get("use_cpu") else "cpu")
    model.eval()
    tokenizer = getattr(processor, "tokenizer", processor)
    records, policies = [], []
    cfg = env_config(config)
    for episode in range(episodes):
        session, holdout, metadata = prepare_case(cfg, episode, seed_start, private_rollouts)

        def editor(session):
            inputs = inference_inputs(processor, session, config.get("visual_observations", False),
                                      config.get("enable_thinking", False)).to(model.device)
            if inputs["input_ids"].shape[1] > config.get("max_prompt_tokens", 3072) + 512:
                raise ValueError("Prompt exceeds configured text+image budget")
            generated = model.generate(**inputs, max_new_tokens=config.get("max_completion_length", 256),
                        do_sample=False, pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        record = evaluate_case(session, holdout, metadata, editor)
        records.append(record)
        policies.append(session.env.weights[0].clone())
        print(json.dumps({k: v for k, v in record.items() if k != "replies"}), flush=True)
    return records, torch.stack(policies)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--adapter")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--seed-start", type=int, default=1000000)
    p.add_argument("--private-rollouts", type=int, default=128)
    p.add_argument("--output-dir", default="runs/llm-eval")
    p.add_argument("--split", choices=("train", "validation", "test_id", "test_ood"))
    p.add_argument("--representation", choices=("original", "symmetry"))
    p.add_argument("--hidden", type=int, help="Evaluate transfer to a new inner architecture width")
    args = p.parse_args()
    config = load_config(args.config)
    config.setdefault("env", {})
    if args.split:
        config["env"]["split"] = args.split
    if args.hidden is not None:
        config["env"]["hidden"] = args.hidden
    if args.representation:
        config["env"].update(permute_hidden=args.representation == "symmetry",
                              sign_symmetry=args.representation == "symmetry")
    records, weights = run(config, args.adapter, args.episodes, args.seed_start, args.private_rollouts)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/"episodes.jsonl").write_text("\n".join(json.dumps(r) for r in records)+"\n")
    (output/"summary.json").write_text(json.dumps(summarize(records), indent=2)+"\n")
    torch.save({"weights": weights, "config": config}, output/"inner_policies.pt")


if __name__ == "__main__":
    main()
