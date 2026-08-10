"""
Baseline 2: Conditional Generative Adversarial Network (cGAN) Inverse Generator.

Includes Generator G(z, condition) and Discriminator D(pattern, condition).
"""

from typing import Tuple
import torch
import torch.nn as nn


class CGANGenerator(nn.Module):
    """
    cGAN Generator Network.
    Input: z (64) + condition (402) = 466.
    """

    def __init__(self, latent_dim: int = 64, s11_dim: int = 402, pattern_dim: int = 32):
        super(CGANGenerator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + s11_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, pattern_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, condition], dim=-1)
        return self.net(x)


class CGANDiscriminator(nn.Module):
    """
    cGAN Discriminator Network.
    Input: pattern (32) + condition (402) = 434.
    """

    def __init__(self, pattern_dim: int = 32, s11_dim: int = 402):
        super(CGANDiscriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(pattern_dim + s11_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, pattern: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = torch.cat([pattern, condition], dim=-1)
        return self.net(x)
