"""
CVAE Reconstruction Network (Decoder).

Decodes latent vector z (64-dim) concatenated with target S11 condition (402-dim) into 1024 continuous topology variables.
Architecture: (64 + 402 = 466) -> 512 -> 1024 -> 1024 -> 1024
"""

import torch
import torch.nn as nn


class CVAEDecoder(nn.Module):
    """
    Reconstruction Network for decoding latent vector z and target S11 condition into 1024 continuous variables.
    """

    def __init__(self, latent_dim: int = 64, s11_dim: int = 402, output_dim: int = 1024):
        super(CVAEDecoder, self).__init__()

        self.input_dim = latent_dim + s11_dim  # 466

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, output_dim),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (batch_size, latent_dim) sampled latent vector.
            condition: (batch_size, 402) target S11 condition vector.

        Returns:
            (batch_size, 1024) continuous topology variables.
        """
        x = torch.cat([z, condition], dim=-1)
        return self.net(x)
