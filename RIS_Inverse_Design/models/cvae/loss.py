"""
CVAE Loss Function Module.

Loss = Reconstruction Loss (MSE) + beta * KL Divergence
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class CVAELoss(nn.Module):
    """
    CVAE Loss Function = Pattern Reconstruction MSE Loss + beta * KL Divergence.
    """

    def __init__(self, beta: float = 0.001):
        super(CVAELoss, self).__init__()
        self.beta = beta
        self.mse = nn.MSELoss()

    def forward(
        self,
        recon_pattern: torch.Tensor,
        target_pattern: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            recon_pattern: (batch_size, 32) generated continuous pattern.
            target_pattern: (batch_size, 32) ground-truth binary pattern.
            mu: (batch_size, latent_dim) latent mean vector.
            logvar: (batch_size, latent_dim) latent log-variance vector.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        # Reconstruction Loss (MSE)
        recon_loss = self.mse(recon_pattern, target_pattern)

        # KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

        # Total Loss
        total_loss = recon_loss + self.beta * kl_loss

        metrics = {
            "total_loss": total_loss.item(),
            "recon_loss": recon_loss.item(),
            "kl_loss": kl_loss.item(),
            "weighted_kl": (self.beta * kl_loss).item(),
        }

        return total_loss, metrics
