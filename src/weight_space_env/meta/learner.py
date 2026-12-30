"""Small functional learners; inner gradients stop at the environment boundary."""
import math
import torch


class MLPLearner:
    def __init__(self, config, generator):
        self.config = config
        i, h, o = config.input_dim, config.hidden, config.output_dim
        if h:
            shapes = [("w1", (h, i)), ("b1", (h,)), ("w2", (o, h)), ("b2", (o,))]
        else:
            shapes = [("weight", (o, i)), ("bias", (o,))]
        self.layout, start = [], 0
        for name, shape in shapes:
            size = math.prod(shape)
            self.layout.append(dict(name=name, shape=list(shape), start=start, stop=start+size))
            start += size
        self.weights = torch.randn(start, generator=generator)*0.15
        self.initial_weights = self.weights.clone()
        self.m = torch.zeros_like(self.weights)
        self.v = torch.zeros_like(self.weights)
        self.adam_steps = 0
        self.rule_state = {}
        self.diagnostics = {}

    def forward(self, x, weights=None):
        weights = self.weights if weights is None else weights
        tensors = [weights[t["start"]:t["stop"]].view(t["shape"]) for t in self.layout]
        z = x
        for index in range(0, len(tensors), 2):
            z = torch.nn.functional.linear(z, tensors[index], tensors[index+1])
            if index+2 < len(tensors):
                z = z.tanh()
        return z

    def snapshot(self):
        return {"architecture": [self.config.input_dim, *([self.config.hidden] if self.config.hidden else []), self.config.output_dim],
                "hidden_activation": "tanh", "output_activation": "linear", "flatten_order": "row-major",
                "tensors": [{**t, "shape": list(t["shape"])} for t in self.layout], "weights": self.weights.tolist(),
                "optimizer": {"adam_steps": self.adam_steps,
                              "moment_norm": self.m.norm().item(), "variance_norm": self.v.norm().item()}}

    def reset(self):
        self.weights = self.initial_weights.clone()
        self.rule_state.clear()
        self.diagnostics.clear()
        self.m.zero_()
        self.v.zero_()
        self.adam_steps = 0

    def train(self, task, x, y, steps, lr, optimizer, scope, weight_decay, rule=None):
        from .optimizer_rules import transform
        rule_state = dict(self.rule_state)
        # Work locally and commit atomically after success; no outer graph.
        weights, m, v, count = self.weights.clone(), self.m.clone(), self.v.clone(), self.adam_steps
        mask = torch.ones_like(weights)
        if scope == "head" and self.config.hidden:
            mask[:self.layout[-2]["start"]] = 0
        with torch.enable_grad():
            for _ in range(steps):
                weights = weights.detach().requires_grad_(True)
                loss = task.loss(self.forward(x, weights), y)
                grad = torch.autograd.grad(loss, weights)[0].detach()
                grad = (grad+weight_decay*weights.detach())*mask
                raw_grad = grad
                if optimizer == "rule":
                    update = transform(grad, rule, rule_state, mask.bool())
                else:
                    grad = grad/grad.norm().clamp_min(1.0)
                    update = grad
                if optimizer == "adam":
                    count += 1
                    m = 0.9*m+0.1*grad
                    v = 0.999*v+0.001*grad.square()
                    update = (m/(1-0.9**count))/((v/(1-0.999**count)).sqrt()+1e-8)
                previous = weights.detach()
                weights = (weights.detach()-lr*update*mask).clamp(-self.config.weight_limit, self.config.weight_limit)
                if not torch.isfinite(weights).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite inner optimization; weights rolled back")
        self.rule_state = rule_state
        if self.config.backend_options.get("optimizer_rules"):
            self.diagnostics = {"last_gradient_norm":raw_grad.norm().item(),
                                "last_update_norm":(weights-previous).norm().item(),
                                "optimizer":optimizer, "active_rule_states":sorted(rule_state)}
        self.weights, self.m, self.v, self.adam_steps = weights.detach(), m.detach(), v.detach(), count
