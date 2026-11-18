"""Public-only text-student baselines and bounded cold-start demonstrations."""
import json
import hashlib
import random
import math

from .llm_tasks import public_augmentations
from .curation import verified_ids

LLM_BASELINES = ("noop","fewshot","fixed_lora","random_data","source_synthesis","active_lora","curated_lora","feedback_lora")


def llm_baseline(name,lr=2e-4,steps=2):
    if name not in LLM_BASELINES:
        raise ValueError("Unknown LLM student baseline")

    def policy(obs):
        allowed = obs["actions"]["allowed"]
        if name == "fewshot" and "context" not in allowed:
            raise ValueError("fewshot requires context capability; use the combined config for that comparison")
        if name == "active_lora" and "label" not in allowed:
            raise ValueError("active_lora requires label capability")
        if name == "curated_lora" and "select" not in allowed:
            raise ValueError("curated_lora requires select capability")
        action = {"op":"stop"}
        mode = obs["model"]["context_mode"]
        if name == "fewshot":
            if mode == "none" and "context" in allowed:
                action = {"op":"context","mode":"source_examples","ids":list(range(len(obs["support"]["examples"])))}
        elif name != "noop":
            budget = obs["budgets"]
            dataset = obs["dataset"]
            verified = verified_ids(obs) if name == "curated_lora" else None
            if verified and verified != obs["selected_ids"]:
                action = {"op":"select","ids":verified}
            elif (name == "active_lora" or verified == []) and "label" in allowed and budget["labels_remaining"] and not any(p["origin"] == "label" for p in dataset) and obs["unlabeled_pool"]:
                action = {"op":"label","ids":[row["id"] for row in obs["unlabeled_pool"][:min(4,budget["labels_remaining"])]]}
            elif verified == []:
                action = {"op":"stop"}
            elif name == "source_synthesis" and not any(p["origin"] == "synthetic" for p in dataset) and "synthesize" in allowed:
                rows = public_augmentations(obs)[:budget["synthetic_examples_remaining"]]
                if rows:
                    action = {"op":"synthesize","examples":rows}
            else:
                ids = list(obs["selected_ids"])
                if name == "random_data":
                    # Reproducible uniform subset; no access to private answers.
                    ids = list(range(len(dataset)))
                    seed = int.from_bytes(hashlib.sha256(obs["source"].encode()).digest()[:8],"big")
                    random.Random(seed).shuffle(ids)
                    ids = ids[:max(1,len(ids)//2)]
                per_step = sum(obs["training_tokens_per_example"][i] for i in ids)
                count = min(steps or budget["gradient_steps_remaining"],budget["gradient_steps_remaining"],
                    budget["training_examples_remaining"]//len(ids),budget["training_tokens_remaining"]//per_step)
                try:
                    memory = json.loads(obs["trial"]["memory"] or "{}")
                except (ValueError,TypeError):
                    memory = {}
                chosen_lr = lr
                if name == "feedback_lora":
                    chosen_lr = memory.get("lr",lr)
                    if obs["feedback"]["score"] < memory.get("score",obs["feedback"]["score"]):
                        chosen_lr = max(1e-6,chosen_lr/2)
                if count and "train" in allowed:
                    action = {"op":"train","steps":count,"lr":chosen_lr,"optimizer":"adamw","ids":ids}
        note = json.dumps({"score":obs["feedback"]["score"],"lr":action.get("lr",lr)},separators=(",",":"))
        return {"action":action,"memory":note[:obs["trial"]["memory_chars_limit"]]}
    return policy


def llm_teacher_plan(episode):
    """Select a bounded candidate schedule using feedback only, never finish().

    Offline teacher search has additional compute and is reported as such. It
    supplies a format/behavior warm start, not evidence of meta-learning.
    """
    from .trials import TrialConfig,trial_observation
    rates = episode.options.get("teacher_lrs",[episode.options.get("teacher_lr",2e-4)])
    if not isinstance(rates,list) or not rates or any(type(lr) not in (int,float) or not math.isfinite(lr) or not 1e-6 <= lr <= .01 for lr in rates):
        raise ValueError("teacher_lrs must contain valid student learning rates")
    candidates = [("noop",rates[0])]
    if "context" in episode.config.allowed_ops:
        candidates.append(("fewshot",rates[0]))
    for lr in rates:
        candidates.extend((name,lr) for name in ("fixed_lora","source_synthesis","feedback_lora"))
        if "label" in episode.config.allowed_ops and episode.config.label_budget:
            candidates.append(("active_lora",lr))
        if "select" in episode.config.allowed_ops:
            candidates.append(("curated_lora",lr))
    best, value = [{"op":"stop"}], -float("inf")
    for name,lr in candidates:
        branch, plan = episode.clone(), []
        policy, memory = llm_baseline(name,lr=lr), ""
        while not branch.done:
            reply = policy(trial_observation(branch,TrialConfig(episodes=1),0,memory))
            action,memory = reply["action"],reply["memory"]
            event = branch.step(action)
            if not event["valid"]:
                break
            plan.append(action)
        public = branch.snapshot()["feedback"]
        if episode.options.get("teacher_metric","score") == "relative_loss":
            initial = branch.initial_feedback["content_loss"]
            score = (initial-public["content_loss"])/max(initial,.1)-branch.total_cost
        else:
            score = public["score"]-branch.total_cost
        if score > value:
            best,value = plan or [{"op":"stop"}],score
    return {"plan":best}
