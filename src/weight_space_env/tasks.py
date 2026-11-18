"""Three procedural inner task families sharing a four-input, two-output policy."""
import torch

TASKS = ("bandit", "reach", "stabilize")
SCORING_REVISION = "legacy-exp-generalization-reciprocal-v1"
DESCRIPTIONS = {
    "bandit": "Match tanh(target_matrix @ context). Reward exp(-3 * mean squared error).",
    "reach": "Drive relative position to zero with bounded 2D acceleration; damp velocity.",
    "stabilize": "Stabilize an unstable 2D spring at zero using bounded acceleration.",
}


def control_start(probes, context=None):
    pos = probes[..., :2].clone()
    if context is not None:
        pos += context[:, None, 4:6]
    return pos, probes[..., 2:].clone()*0.3


def control_step(pos, vel, actions, spec, context=None):
    if context is None:
        gain, drag, spring = (spec[:, i, None, None] for i in (11, 12, 13))
        vel = (drag*vel + 0.15*(gain*actions+spring*pos)).clamp(-8, 8)
        return (pos+0.15*vel).clamp(-8, 8), vel
    goal = context[:, None, 4:6]
    actuation = torch.bmm(actions, context[:, :4].view(-1, 2, 2).transpose(1, 2))
    stiffness = torch.bmm(pos-goal, context[:, 8:12].view(-1, 2, 2).transpose(1, 2))
    dt = context[:, 16, None, None]
    force = (spec[:, 11, None, None]*actuation + spec[:, 13, None, None]*(pos-goal)
             + stiffness + context[:, None, 6:8])
    vel = (spec[:, 12, None, None]*vel + dt*force).clamp(-8, 8)
    return (pos+dt*vel).clamp(-8, 8), vel


@torch.no_grad()
def control_rollout(layout, weights, spec, probes, horizon, context=None, record=False):
    pos, vel = control_start(probes, context)
    cost = torch.zeros(len(weights), device=weights.device)
    states = [torch.cat((pos, vel), -1)] if record else None
    actions = [] if record else None
    for _ in range(horizon):
        a = layout.forward(weights, torch.cat((pos, vel), -1))
        pos, vel = control_step(pos, vel, a, spec, context)
        if context is None:
            cost += (pos.square().sum(-1) + 0.05*vel.square().sum(-1)
                     + 0.005*a.square().sum(-1)).mean(1)
        else:
            error = pos-context[:, None, 4:6]
            cost += ((error.square()*context[:, None, 12:14]).sum(-1)
                     + context[:, 14, None]*vel.square().sum(-1)
                     + context[:, 15, None]*a.square().sum(-1)).mean(1)
        if record:
            states.append(torch.cat((pos, vel), -1))
            actions.append(a)
    score = torch.exp(-cost/horizon) if context is None else 1/(1+cost/horizon)
    return (score, torch.stack(states, 1) if record else None,
            torch.stack(actions, 1) if record else None)


@torch.no_grad()
def score_policies(layout, weights, task_ids, spec, probes, horizon, context=None):
    """Common random numbers: identical probes before/after every weight edit.

    spec = onehot(3), target_matrix(8), gain, drag, spring.
    Each row is an independent task; all trajectories are tensorized.
    """
    actions = layout.forward(weights, probes)
    target = torch.tanh(torch.bmm(probes, spec[:, 3:11].view(-1, 2, 4).transpose(1, 2)))
    bandit_score = torch.exp(-3 * (actions - target).square().mean((1, 2)))
    # Skip simulation entirely for the fastest curriculum stage.
    if bool((task_ids == 0).all()):
        return bandit_score
    control_score, _, _ = control_rollout(layout, weights, spec, probes, horizon, context)
    return torch.where(task_ids == 0, bandit_score, control_score)
