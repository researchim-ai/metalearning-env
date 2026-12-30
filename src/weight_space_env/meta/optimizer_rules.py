"""Bounded tensor operations for controller-designed MLP and LoRA updates."""
import math
import torch

REVISION = "optimizer-rules-v1"
DEFAULT_RULE = [{"op":"clip","norm":1.}, {"op":"rms","beta":.95}, {"op":"momentum","beta":.8}]
CONTRACT = {
    "example": {"op":"train","optimizer":"rule","lr":.03,"steps":4,"rule":DEFAULT_RULE},
    "order": "Start with gradient plus weight decay on active weights. Apply 1..5 distinct operations in order, then subtract lr times the result.",
    "operations": {"clip":"global norm cap, norm 0.0001..10", "sign":"coordinate sign",
                   "normalize":"unit global L2 norm", "momentum":"bias-corrected EMA, beta 0..0.9999",
                   "rms":"divide by bias-corrected RMS, beta 0..0.9999. Optional source: input (default) or gradient (after leading clip, before momentum)."},
    "state": "Independent running statistics per operation and coordinate persist across calls, even if reordered. reset clears them."
}


def validate_rule(rule):
    if not isinstance(rule,list) or not 1 <= len(rule) <= 5:
        raise ValueError("Expected 1..5 optimizer operations")
    seen=set()
    for item in rule:
        op=item.get("op") if isinstance(item,dict) else None
        if not isinstance(op,str) or op not in CONTRACT["operations"] or op in seen:
            raise ValueError("Unknown or repeated optimizer operation")
        seen.add(op)
        if op in ("sign","normalize"):
            if set(item)!={"op"}:
                raise ValueError("Unexpected optimizer arguments")
            continue
        key,low,high = ("norm",1e-4,10.) if op=="clip" else ("beta",0.,.9999)
        value=item.get(key)
        fields={"op",key}
        if op=="rms" and "source" in item:
            fields.add("source")
            if item["source"] not in ("input","gradient"):
                raise ValueError("Invalid RMS source")
        if set(item)!=fields or type(value) not in (int,float) or not low<=value<=high or not math.isfinite(value):
            raise ValueError(f"Invalid optimizer {key}")


def transform(vector, rule, state, active=None):
    """State is local to the pending transaction. Never mutate saved tensors."""
    gradient = vector
    for index,item in enumerate(rule):
        op=item["op"]
        if op=="clip":
            vector=vector/(vector.norm()/item["norm"]).clamp_min(1.)
            if index == 0:
                gradient = vector
        elif op=="sign":
            vector=vector.sign()
        elif op=="normalize":
            vector=vector/vector.norm().clamp_min(1e-8)
        else:
            beta=item["beta"]
            if op in state:
                mean,mass=state[op]
            else:
                mean=torch.zeros_like(vector)
                mass=torch.zeros_like(vector) if active is not None else vector.new_zeros(())
            source=gradient if item.get("source")=="gradient" else vector
            sample=source.square() if op=="rms" else vector
            next_mean=beta*mean+(1-beta)*sample
            next_mass=beta*mass+(1-beta)
            if active is None:
                # All adapter coordinates move together. One scalar mass per EMA.
                mean,mass=next_mean,next_mass
            else:
                mean=torch.where(active,next_mean,mean)
                mass=torch.where(active,next_mass,mass)
            state[op]=(mean,mass)
            corrected=mean/mass.clamp_min(1e-8)
            update=corrected if op=="momentum" else vector/(corrected.sqrt()+1e-8)
            vector=update if active is None else torch.where(active,update,0.)
        if not torch.isfinite(vector).all():
            raise FloatingPointError("Nonfinite optimizer update")
    return vector


LORA_REVISION = REVISION+"-lora-v1"


@torch.no_grad()
def adapter_step(parameters, rule, state, lr, weight_decay):
    """Apply one global FP32 transform to LoRA parameters in stable model order."""
    if any(p.grad is None for p in parameters):
        raise ValueError("Rule optimizer requires gradients for all adapter parameters")
    vector = torch.cat([p.grad.detach().reshape(-1) for p in parameters]).float()
    if weight_decay:
        vector.add_(torch.cat([p.detach().reshape(-1) for p in parameters]),alpha=weight_decay)
    update = transform(vector,rule,state)
    # A controller may compose sign and RMS in either order. Limit runaway
    # amplification when an RMS denominator is close to zero.
    update = update/(update.norm()/math.sqrt(update.numel())).clamp_min(1.)
    for p,delta in zip(parameters,update.split([p.numel() for p in parameters]),strict=True):
        p.add_(delta.view_as(p),alpha=-lr)
