"""Public-only baseline dispatcher across the common observation contract."""
import json

from .agent_baselines import agent_policy
from .llm_baselines import llm_baseline


def universal_baseline():
    agent = agent_policy()
    student = llm_baseline("feedback_lora")
    def policy(obs):
        backend = obs.get("backend")
        if backend == "repair_lab":
            from .repair_lab import repair_policy
            return repair_policy(obs)
        if backend == "inner_rl":
            from .inner_rl import inner_policy
            return inner_policy(obs)
        if backend == "continual_harness":
            from .continual import continual_policy
            return continual_policy(obs)
        if backend == "harness":
            from .harness import harness_policy
            return harness_policy(obs)
        if backend == "stream_memory":
            from .stream_memory import memory_policy
            return memory_policy(obs)
        if backend == "agent" or obs.get("kind") == "active_system_identification":
            return agent(obs)
        if obs.get("kind")=="adaptive_optimizer_search":
            return llm_baseline("adaptive_search")(obs)
        if obs.get("kind")=="blind_optimizer_choice":
            return llm_baseline("lower_loss")(obs)
        if backend == "llm_student" or obs.get("kind") == "causal_lm_adaptation":
            return student(obs)
        allowed = obs["actions"]["allowed"]
        if "train" not in allowed or "inputs" not in obs.get("support",{}):
            return {"action":{"op":"stop"},"memory":""}
        count = len(obs["support"]["inputs"])
        remaining = min(4,obs["budgets"]["gradient_steps_remaining"],obs["budgets"]["training_examples_remaining"]//count)
        try:
            note = json.loads(obs["trial"]["memory"] or "{}")
        except (ValueError,TypeError):
            note = {}
        lr = note.get("lr",.03) if isinstance(note,dict) else .03
        if isinstance(note,dict) and obs["feedback"]["score"] < note.get("score",obs["feedback"]["score"]):
            lr = max(1e-5,lr/2)
        action = {"op":"train","steps":remaining,"lr":lr,"optimizer":"adam"} if remaining else {"op":"stop"}
        memory = json.dumps({"lr":lr,"score":obs["feedback"]["score"]},separators=(",",":"))
        return {"action":action,"memory":memory[:obs["trial"]["memory_chars_limit"]]}
    return policy
