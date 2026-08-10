"""
Proximal Policy Optimization (PPO) Reinforcement Learning Agent for RIS Topology Design.

Actor-Critic policy network taking target S11 (402) and state vector as input
and outputting Bernoulli probabilities over 32 binary RIS pixels.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.distributions as distributions


class PPORISAgent(nn.Module):
    """
    PPO Actor-Critic Policy Network for Binary Topology Decision-Making.
    """

    def __init__(self, state_dim: int = 402, action_dim: int = 32):
        super(PPORISAgent, self).__init__()

        # Actor Network (Policy: Bernoulliprobabilities for 32 pixels)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_dim),
            nn.Sigmoid(),
        )

        # Critic Network (Value Function estimation)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = self.actor(state)
        val = self.critic(state)
        return probs, val

    def select_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples 32 binary decisions from Bernoulli distribution.
        """
        probs, val = self.forward(state)
        dist = distributions.Bernoulli(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, val
