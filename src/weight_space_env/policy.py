"""Explicit tensor layout: no modules, optimizers, or per-model Python loops."""
import torch


class PolicyLayout:
    def __init__(self, hidden: int = 0):
        if hidden < 0:
            raise ValueError("hidden must be nonnegative")
        self.hidden = hidden
        self.size = 10 if hidden == 0 else 7 * hidden + 2

    def tensors(self):
        if not self.hidden:
            return [{"name": "weight", "shape": [2, 4], "start": 0, "stop": 8},
                    {"name": "bias", "shape": [2], "start": 8, "stop": 10}]
        h = self.hidden
        return [{"name": "w1", "shape": [h, 4], "start": 0, "stop": 4*h},
                {"name": "b1", "shape": [h], "start": 4*h, "stop": 5*h},
                {"name": "w2", "shape": [2, h], "start": 5*h, "stop": 7*h},
                {"name": "b2", "shape": [2], "start": 7*h, "stop": 7*h+2}]

    def forward(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """weights [B,P], x [B,K,4] -> bounded actions [B,K,2]."""
        b = weights.shape[0]
        if not self.hidden:
            return torch.tanh(torch.bmm(x, weights[:, :8].view(b, 2, 4).transpose(1, 2))
                              + weights[:, None, 8:10])
        h = self.hidden
        z = torch.tanh(torch.bmm(x, weights[:, :4*h].view(b, h, 4).transpose(1, 2))
                       + weights[:, None, 4*h:5*h])
        return torch.tanh(torch.bmm(z, weights[:, 5*h:7*h].view(b, 2, h).transpose(1, 2))
                          + weights[:, None, 7*h:])

    def permute(self, weights, permutations, signs=None):
        """Exact tanh symmetries, preserving the policy function and flat layout.

        A hidden unit's input row, bias and output column move together. Optional
        sign flips are exact because tanh is odd. No information about the
        original ordering is needed to run the resulting network.
        """
        if not self.hidden:
            raise ValueError("Hidden-unit symmetries require a hidden layer")
        b, h = weights.shape[0], self.hidden
        permutations = torch.as_tensor(permutations, device=weights.device)
        if permutations.dtype != torch.long or permutations.shape != (b, h):
            raise ValueError("Expected int64 permutations [batch, hidden]")
        if not torch.equal(permutations.sort(1).values, torch.arange(h, device=weights.device).expand(b, -1)):
            raise ValueError("Each row must be a permutation of hidden units")
        if signs is None:
            signs = torch.ones(b, h, device=weights.device)
        signs = torch.as_tensor(signs, device=weights.device, dtype=weights.dtype)
        if signs.shape != (b, h) or not bool(((signs == 1) | (signs == -1)).all()):
            raise ValueError("signs must be +1/-1 with shape [batch, hidden]")
        w1 = weights[:, :4*h].reshape(b, h, 4).gather(1, permutations[..., None].expand(-1, -1, 4))
        b1 = weights[:, 4*h:5*h].gather(1, permutations)
        w2 = weights[:, 5*h:7*h].reshape(b, 2, h).gather(2, permutations[:, None].expand(-1, 2, -1))
        return torch.cat(((w1*signs[..., None]).flatten(1), b1*signs,
                          (w2*signs[:, None]).flatten(1), weights[:, 7*h:]), 1)

    def embed_linear(self, linear_weights, scale=0.8, basis=None):
        """Construct an approximate controller seed, without training or fitting.

        Four tanh features approximate identity locally. The clean seed is a
        task generator aid, not an optimal policy or a label exposed to editors.
        """
        if not self.hidden:
            return linear_weights.clone()
        if self.hidden < 4:
            raise ValueError("Constructive controller initialization needs hidden >= 4")
        b, h = linear_weights.shape[0], self.hidden
        result = linear_weights.new_zeros(b, self.size)
        if basis is None:
            result[:, :4*h].view(b, h, 4)[:, :4] = torch.eye(4, device=result.device)*scale
            result[:, 5*h:7*h].view(b, 2, h)[:, :, :4] = linear_weights[:, :8].view(b, 2, 4)/scale
        else:
            if basis.shape != (b, h, 4):
                raise ValueError("Expected feature basis [batch, hidden, 4]")
            first = basis*scale
            result[:, :4*h] = first.flatten(1)
            result[:, 5*h:7*h] = torch.bmm(linear_weights[:, :8].view(b, 2, 4),
                                           torch.linalg.pinv(first)).flatten(1)
        result[:, 7*h:] = linear_weights[:, 8:]
        return result
