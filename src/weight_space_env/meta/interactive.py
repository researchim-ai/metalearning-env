"""On-policy language trajectories, separate prompt/response replay and GRPO loss."""
from dataclasses import dataclass
import inspect
import math
import time

import torch

from .trials import trial_messages


@dataclass
class Response:
    prompt: dict
    completion: torch.Tensor
    old_logps: torch.Tensor


def _base(model):
    while hasattr(model, "module"):
        model = model.module
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def replay_inputs(response, device):
    prefix = response.prompt["input_ids"].to(device)
    completion = response.completion.to(device).view(1, -1)
    if prefix.shape[0]!=1 or not completion.numel():
        raise ValueError("Response replay expects one nonempty sequence")
    result = {k:v.to(device) if isinstance(v, torch.Tensor) else v for k,v in response.prompt.items()}
    result["input_ids"] = torch.cat((prefix, completion), -1)
    mask = response.prompt.get("attention_mask", torch.ones_like(prefix)).to(device)
    result["attention_mask"] = torch.cat((mask, torch.ones_like(completion)), -1)
    # Recompute positions from the complete multimodal sequence, if applicable.
    result.pop("position_ids", None)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in result:
            result[key] = torch.cat((result[key], torch.zeros_like(completion)), -1)
    result["use_cache"] = False
    return result


def token_logps(model, response, device):
    """Only assistant tokens are labels. Feedback/memory in prompts has no loss.

    Recent Qwen/GPT2 implementations support logits_to_keep, avoiding the huge
    [prompt_length,vocabulary] logits allocation during replay.
    """
    inputs = replay_inputs(response, device)
    n = response.completion.numel()
    if "logits_to_keep" in inspect.signature(_base(model).forward).parameters:
        inputs["logits_to_keep"] = n+1
    logits = model(**inputs).logits[:, -(n+1):-1].float()
    labels = response.completion.to(device).view(1, -1, 1)
    return (logits.gather(-1, labels).squeeze(-1)-logits.logsumexp(-1)).squeeze(0)


class LanguageSampler:
    def __init__(self, model, processor, config, device, sample=True, autocast=None, record_logps=None):
        self.model, self.processor, self.config, self.device = model, processor, config, device
        self.sample = sample
        self.autocast = autocast
        self.record_logps = sample if record_logps is None else record_logps
        self.responses = []
        self.usage = dict(calls=0, prompt_tokens=0, completion_tokens=0, seconds=0., truncated=0)

    @torch.no_grad()
    def __call__(self, observation):
        from contextlib import nullcontext
        from transformers import GenerationConfig
        started = time.perf_counter()
        images = observation.pop("_images", None)
        messages = trial_messages(observation)
        if images:
            messages[-1]["content"] = [*[{"type":"image", "image":im} for im in images],
                                       {"type":"text", "text":messages[-1]["content"]}]
        encoded = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=self.config.get("enable_thinking", False), return_dict=True, return_tensors="pt")
        if encoded["input_ids"].shape[-1]>self.config.get("max_prompt_tokens", 4096):
            raise ValueError("Interactive context exceeds max_prompt_tokens; reduce model/support/pool/memory sizes")
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        # Fresh config prevents hidden top-k/repetition penalties from the base
        # model card. Stochastic training is exactly temperature=1, full softmax.
        generation = GenerationConfig(do_sample=self.sample, top_k=0, top_p=1., temperature=1.,
            repetition_penalty=1., max_new_tokens=self.config.get("max_completion_length", 192),
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id, use_cache=True)
        inputs = {k:v.to(self.device) if isinstance(v, torch.Tensor) else v for k,v in encoded.items()}
        with self.autocast() if self.autocast else nullcontext():
            output = self.model.generate(**inputs, generation_config=generation)
            completion = output[0, inputs["input_ids"].shape[-1]:].detach().cpu()
            if self.record_logps:
                response = Response({k:v.detach().cpu() if isinstance(v, torch.Tensor) else v for k,v in encoded.items()},
                                    completion, torch.empty(0))
                response.old_logps = token_logps(self.model, response, self.device).detach().cpu()
                self.responses.append(response)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += inputs["input_ids"].shape[-1]
        self.usage["completion_tokens"] += completion.numel()
        self.usage["truncated"] += int(completion[-1].item()!=tokenizer.eos_token_id)
        text = tokenizer.decode(completion, skip_special_tokens=True)
        self.usage["seconds"] += time.perf_counter()-started
        return text


def relative_advantages(returns, standardize=False, std_floor=1e-4):
    values = torch.as_tensor(returns, dtype=torch.float32)
    if values.numel()<2 or not torch.isfinite(values).all():
        raise ValueError("Need at least two finite group returns")
    result = values-values.mean()
    if standardize:
        if not math.isfinite(std_floor) or std_floor <= 0:
            raise ValueError("Advantage standard deviation floor must be positive")
        result = result/values.std(unbiased=False).clamp_min(std_floor)
    return result


def clipped_loss(current, old, advantage, clip_low=0.2, clip_high=0.28, reference=None, beta=0.,
                 objective="grpo", importance_cap=2.):
    if current.shape != old.shape or current.ndim!=1 or not current.numel():
        raise ValueError("Token log probabilities must align")
    ratio = (current-old).clamp(-20, 20).exp()
    if objective=="grpo":
        loss = -torch.minimum(ratio*advantage, ratio.clamp(1-clip_low, 1+clip_high)*advantage)
    elif objective=="cispo":
        if importance_cap<=0:
            raise ValueError("CISPO importance cap must be positive")
        # FST v3 Eq.4: truncated IS weights are stop-gradient, rather than
        # clipping the differentiable policy ratio as PPO/GRPO does.
        loss = -ratio.clamp_max(importance_cap).detach()*advantage*current
    else:
        raise ValueError("Unknown interactive policy objective")
    if reference is not None and beta:
        difference = (reference-current).clamp(-20, 20)
        loss = loss+beta*(difference.exp()-difference-1)
    return loss.mean()
