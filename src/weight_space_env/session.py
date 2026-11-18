"""JSON-safe LLM harness. Model replies are data, never executable Python."""
from dataclasses import replace
import math

import torch

from .env import EnvConfig, WeightSpaceBatch
from .tasks import DESCRIPTIONS, TASKS, control_rollout


class EditingSession:
    def __init__(self, config: EnvConfig | None = None):
        self.env = WeightSpaceBatch(replace(config or EnvConfig(), num_envs=1, device="cpu"))
        self.env.reset()

    def snapshot(self):
        e = self.env
        family = TASKS[e.task_ids[0].item()]
        snapshot = {"task": family, "objective": DESCRIPTIONS[family],
                "policy": {"activation": "tanh on every layer", "flatten_order": "row-major",
                           "inputs": ["relative_x / context_0", "relative_y / context_1",
                                      "velocity_x / context_2", "velocity_y / context_3"],
                           "outputs": ["action_x", "action_y"], "tensors": e.layout.tensors(),
                           "weights": e.weights[0].tolist()},
                "task_spec": {"target_matrix": e.spec[0, 3:11].reshape(2, 4).tolist(),
                              "gain": e.spec[0, 11].item(), "drag": e.spec[0, 12].item(),
                              "spring": e.spec[0, 13].item(), "dt": 0.15,
                              "dynamics": "v'=clip(drag*v+dt*(gain*a+spring*p),-8,8); p'=clip(p+dt*v',-8,8)",
                              "control_score": "exp(-mean_t,rollouts(||p'||^2+.05*||v'||^2+.005*||a||^2))",
                              "horizon": e.config.inner_horizon},
                "behavior": {"inputs": e.behavior_probes[0].tolist(),
                             "outputs": e.layout.forward(e.weights, e.behavior_probes)[0].tolist()},
                "score": e.scores[0].item(), "reward": e.last_reward[0].item(),
                "remaining_edits": e.config.edit_budget-e.steps,
                "evaluations_used": e.steps+1,
                "edit_contract": {"format": {"updates": [{"index": 0, "delta": 0.1}]},
                                  "max_abs_delta": e.config.edit_scale,
                                  "weight_limit": e.config.weight_limit,
                                  "note": "One reply = one evaluation, including empty updates. Indices must be unique."}}
        if e.context is not None and family != "bandit":
            ctx = e.context[0]
            snapshot["objective"] = "Reach and hold the specified absolute 2D goal; minimize weighted position, speed and effort costs."
            snapshot["policy"]["inputs"] = ["absolute_x", "absolute_y", "velocity_x", "velocity_y"]
            snapshot["task_spec"].update({
                "actuator_matrix": ctx[:4].view(2, 2).tolist(), "goal": ctx[4:6].tolist(),
                "wind": ctx[6:8].tolist(), "extra_stiffness": ctx[8:12].view(2, 2).tolist(),
                "position_cost": ctx[12:14].tolist(), "velocity_cost": ctx[14].item(),
                "effort_cost": ctx[15].item(), "dt": ctx[16].item(),
                "dynamics": "force=gain*A@a+spring*(p-goal)+K@(p-goal)+wind; v'=clip(drag*v+dt*force,-8,8); p'=clip(p+dt*v',-8,8)",
                "control_score": "1/(1+mean_t,rollouts(sum(position_cost*(p'-goal)^2)+velocity_cost*||v'||^2+effort_cost*||a||^2))"})
            _, states, actions = control_rollout(e.layout, e.weights, e.spec, e.probes[:, :1],
                                                  e.config.inner_horizon, e.context, record=True)
            times = sorted({0, 1, e.config.inner_horizon//2, e.config.inner_horizon-1})
            times = [t for t in times if t < e.config.inner_horizon]
            snapshot["behavior"]["transitions"] = [{"t": t, "state": states[0, t, 0].tolist(),
                "action": actions[0, t, 0].tolist(), "next_state": states[0, t+1, 0].tolist()} for t in times]
        return snapshot

    def edit(self, reply: dict):
        action = self.action_from_reply(reply)
        self.env.step(action)
        return self.snapshot()

    def action_from_reply(self, reply: dict):
        """Validate without mutation; also used by batched GRPO reward scoring."""
        if not isinstance(reply, dict) or set(reply) != {"updates"} or not isinstance(reply["updates"], list):
            raise ValueError("Expected {'updates': [{'index': int, 'delta': number}, ...]}")
        action = torch.zeros_like(self.env.weights)
        seen = set()
        for patch in reply["updates"]:
            if not isinstance(patch, dict) or set(patch) != {"index", "delta"}:
                raise ValueError("Each update requires exactly index and delta")
            i, delta = patch["index"], patch["delta"]
            if type(i) is not int or not 0 <= i < self.env.action_dim or i in seen:
                raise ValueError("Invalid or duplicate weight index")
            if (type(delta) not in (int, float) or not math.isfinite(delta)
                    or abs(delta) > self.env.config.edit_scale+1e-7):
                raise ValueError("Delta must be finite and within max_abs_delta")
            seen.add(i)
            action[0, i] = max(-1., min(1., delta / self.env.config.edit_scale))
        return action
