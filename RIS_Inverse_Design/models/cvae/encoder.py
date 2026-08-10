"""
CVAE Recognition Network (Encoder).

Encodes joint (Pattern 32 + S11 Condition 402 = 434-dim) inputs into continuous Gaussian latent distribution parameters (latent_mu, latent_logvar).
Architecture: 434 -> 512 -> 256 -> 128 -> (latent_mu, latent_logvar)
"""

from typing import Tuple
import torch
import torch.nn as nn


class CVAEEncoder(nn.Module):
    """
    Recognition Network for encoding RIS topological pattern and S11 EM response condition into latent space.
    """

    def __init__(self, pattern_dim: int = 32, s11_dim: int = 402, latent_dim: int = 64):
        super(CVAEEncoder, self).__init__()

        self.input_dim = pattern_dim + s11_dim  # 434

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )

        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

    def forward(self, pattern: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pattern: (batch_size, 32) binary topology.
            condition: (batch_size, 402) target S11 EM response.

        Returns:
            Tuple of (latent_mu, latent_logvar), each of shape (batch_size, latent_dim).
        """
        x = torch.cat([pattern, condition], dim=-1)
        h = self.net(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
