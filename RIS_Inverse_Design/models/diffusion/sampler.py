"""
Reverse Diffusion Sampler (DDPM / DDIM).

Executes reverse diffusion sampling steps to generate binary RIS topologies from noise.
"""

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn

from models.diffusion.scheduler import NoiseScheduler
from models.diffusion.denoiser import ConditionalDenoiser


class DiffusionSampler:
    """
    Reverse diffusion sampler for conditional RIS topology generation.
    """

    def __init__(self, denoiser: ConditionalDenoiser, scheduler: NoiseScheduler, device: torch.device):
        self.denoiser = denoiser.to(device)
        self.scheduler = scheduler
        self.device = device
        self.denoiser.eval()

    def sample(self, condition: torch.Tensor, num_candidates: int = 100) -> np.ndarray:
        """
        Samples num_candidates binary topologies given condition vector.

        Args:
            condition: (402,) or (1, 402) S11 condition vector.
            num_candidates: Candidate count.

        Returns:
            (num_candidates, 32) binary topology numpy array.
        """
        if condition.dim() == 1:
            cond_batch = condition.unsqueeze(0).repeat(num_candidates, 1).to(self.device)
        else:
            cond_batch = condition.repeat(num_candidates, 1).to(self.device)

        # Start from pure Gaussian noise x_T ~ N(0, I_32)
        x = torch.randn(num_candidates, 32, device=self.device)

        with torch.no_grad():
            for step in reversed(range(self.scheduler.timesteps)):
                t = torch.full((num_candidates,), step, device=self.device, dtype=torch.long)
                pred_noise = self.denoiser(x, t, cond_batch)

                beta = self.scheduler.betas[step]
                alpha = self.scheduler.alphas[step]
                alpha_bar = self.scheduler.alphas_cumprod[step]

                if step > 0:
                    noise = torch.randn_like(x)
                else:
                    noise = 0.0

                x = (1.0 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * pred_noise) + torch.sqrt(beta) * noise

        # Threshold continuous output to discrete binary {0, 1}^32
        out_cont = torch.sigmoid(x).cpu().numpy()
        return (out_cont >= 0.5).astype(np.uint8)
