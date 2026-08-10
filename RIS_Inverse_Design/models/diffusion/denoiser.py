"""
1D Conditional Denoising ResNet for RIS Topology Diffusion.

Predicts noise epsilon_theta(x_t, t, condition) given noisy pattern x_t (32), timestep t, and S11 condition (402).
"""

import math
import torch
import torch.nn as nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ConditionalDenoiser(nn.Module):
    """
    1D Denoising Network mapping (x_t: 32, t: 1, c: 402) -> predicted_noise: 32.
    """

    def __init__(self, pattern_dim: int = 32, s11_dim: int = 402, time_dim: int = 64):
        super(ConditionalDenoiser, self).__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        in_dim = pattern_dim + s11_dim + time_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, pattern_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        inp = torch.cat([x_t, condition, t_emb], dim=-1)
        return self.net(inp)
