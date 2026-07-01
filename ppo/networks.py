"""
Actor and Critic networks for PPO.

These are deliberately kept as two separate, small feedforward networks
rather than a single network with two heads sharing a trunk. Sharing a
trunk is a common efficiency optimization, but it also couples the two
learning signals (policy gradient and value regression) through shared
weights, which is a subtlety worth avoiding while first learning how PPO
works. Two independent networks keeps the actor/critic distinction -- the
core conceptual split in actor-critic methods -- visible in the code
itself.

Actor:  state -> a *distribution* over actions (the policy, pi_theta).
        We never output a single action directly; we output the
        parameters of a distribution and sample from it. This is what
        makes exploration possible: early in training the distribution
        is close to uniform/wide, so sampled actions are essentially
        random, and it sharpens as the policy improves.

Critic: state -> a single scalar, the *value* V_phi(s): the expected
        total future reward from this state onward if the current policy
        is followed. The critic doesn't choose actions; it only judges
        how good a state is, which is what makes it possible to compute
        advantages (see ppo/rollout_buffer.py) with much lower variance
        than raw episode returns.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _orthogonal_init(layer: nn.Linear, gain: float) -> nn.Linear:
    # Orthogonal initialization (with a small gain on the final layer of
    # the actor) is a well-known PPO stability trick: it keeps the
    # initial policy close to uniform-random and the initial value
    # estimates close to zero, avoiding large, noisy gradients in the
    # very first updates before the networks have learned anything.
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Actor(nn.Module):
    """Discrete-action policy network: state -> categorical distribution over actions."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal_init(nn.Linear(obs_dim, hidden_size), gain=np.sqrt(2)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_size, hidden_size), gain=np.sqrt(2)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_size, act_dim), gain=0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns raw logits (unnormalized log-probabilities) over actions."""
        return self.net(obs)

    def get_distribution(self, obs: torch.Tensor) -> Categorical:
        logits = self.forward(obs)
        return Categorical(logits=logits)


class Critic(nn.Module):
    """Value network: state -> scalar estimate of expected future return."""

    def __init__(self, obs_dim: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            _orthogonal_init(nn.Linear(obs_dim, hidden_size), gain=np.sqrt(2)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_size, hidden_size), gain=np.sqrt(2)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_size, 1), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)
