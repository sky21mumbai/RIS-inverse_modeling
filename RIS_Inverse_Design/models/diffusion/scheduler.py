"""
Gaussian Noise Scheduler for DDPM/DDIM Diffusion Models.

Computes forward diffusion noisy states q(x_t | x_0) and alpha/beta schedules.
"""

from typing import Tuple
import torch
import torch.nn as nn


class NoiseScheduler:
    """
    Linear beta noise scheduler for 1D diffusion.
    """

    def __init__(self, timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02, device: str = "cpu"):
        self.timesteps = timesteps
        self.device = torch.device(device)

        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """
        Calculates q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise.
        """
        shape = x0.shape
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)

        return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
