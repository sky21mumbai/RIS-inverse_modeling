"""
Baseline 1: Direct Inversion MLP Neural Network.

Maps 402-dimensional S11 EM response directly to 32-dimensional binary RIS topology.
Architecture: Linear(402, 512) -> ReLU -> Linear(512, 256) -> ReLU -> Linear(256, 32) -> Sigmoid
"""

import torch
import torch.nn as nn


class DirectInverseMLP(nn.Module):
    """
    Direct Deterministic Inversion MLP.
    """

    def __init__(self, s11_dim: int = 402, pattern_dim: int = 32):
        super(DirectInverseMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(s11_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, pattern_dim),
            nn.Sigmoid(),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            condition: (batch_size, 402) S11 response.

        Returns:
            (batch_size, 32) continuous topology in [0, 1].
        """
        return self.net(condition)
