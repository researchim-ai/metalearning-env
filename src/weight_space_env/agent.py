import torch
from torch import nn
from torch.distributions import Normal


class Editor(nn.Module):
    """Gaussian weight editor. tanh maps latent actions to bounded weight edits."""
    def __init__(self, observation_dim, action_dim, width=128):
        super().__init__()
        self.observation_dim, self.action_dim, self.width = observation_dim, action_dim, width
        self.actor = nn.Sequential(nn.Linear(observation_dim, width), nn.Tanh(),
                                   nn.Linear(width, width), nn.Tanh(), nn.Linear(width, action_dim))
        self.critic = nn.Sequential(nn.Linear(observation_dim, width), nn.Tanh(),
                                    nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.6))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 2**0.5)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1)

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-4, 1).exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def forward(self, obs):
        return self.actor(obs).tanh()


def load_editor(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Editor(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint
