"""Procedural task distributions and private corruption generators.

Splits are deterministic RNG namespaces, not merely adjacent seed intervals.
test_ood also changes parameter support and holds out corruption operators.
"""
import hashlib

import torch

SPLITS = ("train", "validation", "test_id", "test_ood")
TRAIN_CORRUPTIONS = ("bias_drift", "output_sign", "sparse_noise")
OOD_CORRUPTIONS = ("sensor_sign", "feature_dropout")
CORRUPTIONS = TRAIN_CORRUPTIONS + OOD_CORRUPTIONS
CONTEXT_DIM = 17


def split_seed(seed, split):
    payload = f"weight-space-v1:{split}:{seed}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**63-1)


def sample_context(env):
    """[actuator 2x2, goal 2, wind 2, extra stiffness 2x2, position costs 2,
    velocity cost, effort cost, dt]. All are part of the public specification.
    """
    n, rand = env.config.num_envs, env._rand
    context = torch.zeros(n, CONTEXT_DIM, device=env.device)
    ood = env.config.split == "test_ood"
    if ood:
        angle = (1.2 + 0.7*rand(n))*torch.where(rand(n) < 0.5, -1., 1.)
        env.spec[:, 11] = 0.7 + 0.6*rand(n)
        goal = (0.7 + 0.4*rand(n, 2))*torch.where(rand(n, 2) < 0.5, -1., 1.)
    else:
        angle = (rand(n)*2-1)*0.65
        env.spec[:, 11] = 1.5 + 1.5*rand(n)
        goal = rand(n, 2)-0.5
    # Rotation plus unequal axis strengths prevents one fixed negative-feedback
    # weight matrix from being correct for every task.
    strength = 0.8 + 0.4*rand(n, 2)
    cs, sn = angle.cos(), angle.sin()
    context[:, :4] = torch.stack((cs*strength[:, 0], -sn*strength[:, 1],
                                  sn*strength[:, 0], cs*strength[:, 1]), 1)
    context[:, 4:6] = goal
    context[:, 6:8] = (rand(n, 2)*2-1)*(0.35 if ood else 0.15)
    context[:, 8:12] = (rand(n, 4)*2-1)*(0.3 if ood else 0.1)
    context[:, 12:14] = 0.5 + 1.5*rand(n, 2)
    context[:, 14] = 0.03 + 0.09*rand(n)
    context[:, 15] = 0.003 + 0.012*rand(n)
    context[:, 16] = 0.12 + 0.06*rand(n)
    # Contextual bandit remains only a translation sanity check.
    context[env.task_ids == 0, 4:8] = 0
    return context


def linear_controller(spec, context=None):
    """Public-model PD baseline, not a learned editor or an optimal controller."""
    b = len(spec)
    result = spec.new_zeros(b, 10)
    if context is None:
        result[:, 0] = result[:, 5] = -1.5
        result[:, 2] = result[:, 7] = -1.2
    else:
        eye = torch.eye(2, device=spec.device).expand(b, -1, -1)
        plant = context[:, :4].reshape(b, 2, 2)*spec[:, 11, None, None]
        inverse = torch.linalg.inv(plant)
        stiffness = context[:, 8:12].reshape(b, 2, 2) + spec[:, 13, None, None]*eye
        kp = 2.0*eye + stiffness
        wp = -torch.bmm(inverse, kp)
        wv = -1.8*inverse
        result[:, :8] = torch.cat((wp, wv), 2).flatten(1)
        result[:, 8:] = torch.bmm(inverse, (
            torch.bmm(kp, context[:, 4:6, None]).squeeze(-1)-context[:, 6:8])[..., None]).squeeze(-1)
    bandit = spec[:, 0] == 1
    result[bandit, :8] = spec[bandit, 3:11]
    result[bandit, 8:] = 0
    return result


def controller_target(layout, current_weights, spec, context=None):
    """Map a public-model controller into the current hidden feature ordering.

    This analytical baseline reads the network just like an editor. It has no
    access to original weights, corruption type, permutation or private probes.
    It preserves full-rank hidden features and maps the desired local linear
    controller through their pseudoinverse. This is weight-matrix algebra,
    not fitting to rollout data or gradient-based inner optimization.
    """
    linear = linear_controller(spec, context)
    target = layout.embed_linear(linear)
    h = layout.hidden
    if not h:
        return target
    b = len(current_weights)
    first = current_weights[:, :4*h].view(b, h, 4)
    inverse = torch.linalg.pinv(first)
    eye = torch.eye(4, device=first.device)
    full_rank = (torch.bmm(inverse, first)-eye).abs().amax((1, 2)) < 1e-3
    output = torch.bmm(linear[:, :8].view(b, 2, 4), inverse).flatten(1)
    target[full_rank, :4*h] = current_weights[full_rank, :4*h]
    target[full_rank, 5*h:7*h] = output[full_rank]
    return target


def damage_policy(layout, weights, kinds, generator, magnitude=0.8):
    """Private generation only; corruption labels/clean weights never enter prompts."""
    damaged = weights.clone()
    n, h = len(weights), layout.hidden
    device = weights.device
    indices = torch.randint(layout.size, (n,), generator=generator, device=device)
    signs = torch.where(torch.rand(n, generator=generator, device=device) < 0.5, -1., 1.)
    for name in CORRUPTIONS:
        rows = torch.tensor([i for i, kind in enumerate(kinds) if kind == name], device=device, dtype=torch.long)
        if not len(rows):
            continue
        if name == "bias_drift":
            damaged[rows, -2:] += signs[rows, None]*magnitude
        elif name == "output_sign":
            if h:
                output = damaged[:, 5*h:7*h].view(n, 2, h)
                output[rows, 0] *= -1
            else:
                damaged[rows, :4] *= -1
        elif name == "sparse_noise":
            # A genuine local fault rather than globally random reinitialization.
            damaged[rows, indices[rows]] += signs[rows]*magnitude
        elif name == "sensor_sign":
            if h:
                damaged[:, :4*h].view(n, h, 4)[rows, :, 0] *= -1
            else:
                damaged[rows, 0] *= -1
                damaged[rows, 4] *= -1
        else:
            if not h:
                damaged[rows, :8] = 0
            else:
                damaged[:, 5*h:7*h].view(n, 2, h)[rows, :, :max(1, h//2)] = 0
    return damaged
