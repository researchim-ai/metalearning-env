"""Offline plan demonstrations selected using feedback, never query labels."""
import torch

from .session import execute_plan


def optimizer_plan(config, optimizer="adam", lr=0.03, active_ids=None, scope="all"):
    plan = []
    if active_ids and "label" in config.allowed_ops:
        plan.append({"op": "label", "ids": list(active_ids)[:config.label_budget]})
    remaining, examples = config.gradient_budget, config.example_budget
    batch_size = config.support_size+(len(plan[0]["ids"]) if plan else 0)
    while remaining and len(plan)<config.action_budget and "train" in config.allowed_ops:
        steps = min(4, remaining, examples//batch_size)
        if not steps:
            break
        plan.append({"op": "train", "steps": steps, "lr": lr, "optimizer": optimizer, "scope": scope})
        remaining -= steps
        examples -= steps*batch_size
    return {"plan": plan}


@torch.no_grad()
def teacher_plan(episode):
    if episode.config.backend == "repair_lab":
        from .repair_lab import repair_policy
        branch,plan=episode.clone(),[]
        while not branch.done:
            action=repair_policy(branch.snapshot())["action"]
            branch.step(action)
            plan.append(action)
        return {"plan":plan}
    if episode.config.backend == "inner_rl":
        from .inner_rl import inner_policy
        branch, plan = episode.clone(), []
        while not branch.done:
            action = inner_policy(branch.snapshot())["action"]
            branch.step(action)
            plan.append(action)
        return {"plan":plan}
    if episode.config.backend == "continual_harness":
        from .continual import teacher_plan as continual_teacher
        return continual_teacher(episode)
    if episode.config.backend == "harness":
        from .harness import teacher_plan as harness_teacher
        return harness_teacher(episode)
    if episode.config.backend == "stream_memory":
        from .stream_memory import memory_policy
        branch, plan = episode.clone(), []
        while not branch.done:
            action = memory_policy(branch.snapshot())["action"]
            branch.step(action)
            plan.append(action)
        return {"plan":plan}
    if episode.config.backend == "agent":
        from .agent_baselines import teacher_plan as agent_teacher
        return agent_teacher(episode)
    if episode.config.backend == "llm_student":
        from .llm_baselines import llm_teacher_plan
        return llm_teacher_plan(episode)
    if episode.config.backend == "policy_repair":
        from ..grpo import teacher_reply
        branch, plan = episode.clone(), []
        for _ in range(episode.config.action_budget):
            reply = teacher_reply(branch.session)
            if not reply["updates"]:
                break
            action = {"op": "edit", **reply}
            branch.step(action)
            plan.append(action)
        return {"plan": plan}
    candidates = [{"plan": []}]
    if "train" in episode.config.allowed_ops:
        for optimizer in ("sgd", "adam"):
            for lr in (0.01, 0.05, 0.15):
                candidates.append(optimizer_plan(episode.config, optimizer, lr))
        if episode.config.backend_options.get("optimizer_rules"):
            from .optimizer_rules import DEFAULT_RULE
            for rule in (DEFAULT_RULE, [{"op":"normalize"}], [{"op":"sign"}]):
                candidate = optimizer_plan(episode.config,"rule",.03)
                for action in candidate["plan"]:
                    action["rule"] = rule
                candidates.append(candidate)
        if episode.config.hidden:
            for lr in (0.05, 0.15):
                candidates.append(optimizer_plan(episode.config, "adam", lr, scope="head"))
        observation = episode.snapshot()
        pool, support = observation.get("unlabeled_pool", {}), observation.get("support", {})
        if ("label" in episode.config.allowed_ops and episode.config.label_budget
                and pool.get("ids") and support.get("inputs")):
            # Query features and query labels never participate in selection.
            distance = torch.cdist(torch.tensor(pool["inputs"]), torch.tensor(support["inputs"])).amin(1)
            positions = distance.argsort(descending=True)[:min(4, episode.config.label_budget)].tolist()
            ids = [pool["ids"][i] for i in positions]
            candidates.append(optimizer_plan(episode.config, "adam", 0.05, ids))
    best_plan, best_value = candidates[0], -float("inf")
    for plan in candidates:
        branch = execute_plan(episode.clone(), plan, finalize=False)
        public = branch.snapshot()
        value = public["feedback"]["score"]-public["costs"]["total"]
        if value>best_value:
            best_plan, best_value = plan, value
    return best_plan
