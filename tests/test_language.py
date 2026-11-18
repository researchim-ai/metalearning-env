import json

import pytest
import torch

from weight_space_env import EnvConfig
from weight_space_env.grpo import teacher_reply
from weight_space_env.language import WeightEditReward, dataset_rows, make_session, parse_completion


def test_reward_siblings_share_state_and_batched_outcomes_match():
    torch.set_num_threads(1)
    config = EnvConfig(tasks=("reach",), rollouts=4, inner_horizon=8)
    reward = WeightEditReward(config)
    s = make_session(config, 5, 2)
    good = teacher_reply(s)
    completions = [json.dumps(good), '{"updates":[]}', 'not json', json.dumps(good)]
    scores = reward(completions, [5]*4, [2]*4)
    assert scores[0] == pytest.approx(scores[3])
    assert scores[0] > scores[1] == 0
    assert scores[2] == -11
    before = reward.session(5, 2).snapshot()
    s.edit(good)
    assert scores[0] == pytest.approx(s.env.last_reward.item()*10, abs=1e-6)
    assert reward.session(5, 2).snapshot() == before
    assert reward.last_metrics["valid_fraction"] == 0.75


def test_strict_json_and_reasoning():
    reply = {"updates": []}
    assert parse_completion('<think>reason</think>\n{"updates": []}') == reply
    assert parse_completion('```json\n{"updates": []}\n```') == reply
    assert parse_completion([{"role": "assistant", "content": '{"updates":[]}'}]) == reply
    for text in ['{"updates":[],"updates":[]}', '<think>unfinished', 'prefix {"updates": []}']:
        with pytest.raises(ValueError):
            parse_completion(text)


def test_visual_dataset_roundtrip():
    pytest.importorskip("PIL")
    config = EnvConfig(tasks=("stabilize",), rollouts=4, inner_horizon=4)
    rows = list(dataset_rows(config, 2, visual=True))
    assert rows[0]["images"][0].size == (256, 256)
    assert rows[0]["images"][0].mode == "RGB"
    assert rows[1]["prefix_steps"] == 1
    prompt = json.loads(rows[0]["prompt"][-1]["content"])
    assert prompt["remaining_edits"] == config.edit_budget
    assert "private" not in rows[0]


def test_prompt_length_counts_input_ids_not_batch_encoding_keys():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from weight_space_env.grpo import prompt_length
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    row = {"prompt": [{"role": "user", "content": "hello "*20}]}
    assert prompt_length(tokenizer, row) == 20


def test_qwen35_hybrid_lora_targets_and_backward():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("Install llm extra for Qwen3.5 architecture test")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from weight_space_env.grpo import load_config
    torch.set_num_threads(1)
    cfg = Qwen3_5Config(text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=1,
                linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"],
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                 "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]}),
                vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                   out_hidden_size=32, num_position_embeddings=16),
                image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
    model = Qwen3_5ForConditionalGeneration(cfg)
    targets = load_config("configs/qwen35_4b_lora_2x3090.json")["target_modules"]
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=targets, task_type="CAUSAL_LM"))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert any("in_proj_qkv" in n for n in trainable)
    assert any("q_proj" in n for n in trainable)
    assert any("down_proj" in n for n in trainable)
    assert not any("visual" in n or "lm_head" in n for n in trainable)
    ids = torch.randint(1, 50, (1, 12))
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if p.requires_grad)
    # Same architecture with real image patch tensors, including multimodal RoPE.
    model.zero_grad(set_to_none=True)
    ids[0, :3] = torch.tensor([62, 60, 63])
    pixels = torch.randn(4, 3*2*16*16)
    loss = model(input_ids=ids, labels=ids, pixel_values=pixels,
                 image_grid_thw=torch.tensor([[1, 2, 2]]), use_cache=False).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for n, p in model.named_parameters() if "visual" in n)
