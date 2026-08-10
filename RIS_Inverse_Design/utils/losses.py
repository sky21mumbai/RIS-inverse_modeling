"""
Loss functions for Forward Predictor and CVAE Generative Model.
Includes ForwardLoss (Real/Imaginary MSE tracking) and CVAELoss (Reconstruction + KL Divergence).
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class ForwardLoss(nn.Module):
    """
    Loss function for Forward Electromagnetic Response Predictor.
    Computes total MSE loss, Real-part MSE, Imaginary-part MSE, and optional passive energy conservation penalty.
    """

    def __init__(self, physics_weight: float = 0.0):
        super(ForwardLoss, self).__init__()
        self.physics_weight = physics_weight
        self.mse = nn.MSELoss()

    def forward(self, pred_s11: torch.Tensor, target_s11: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred_s11: (batch_size, 402) predicted S11.
            target_s11: (batch_size, 402) true S11.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        total_mse = self.mse(pred_s11, target_s11)

        real_pred, imag_pred = pred_s11[:, :201], pred_s11[:, 201:]
        real_true, imag_true = target_s11[:, :201], target_s11[:, 201:]

        real_mse = F.mse_loss(real_pred, real_true)
        imag_mse = F.mse_loss(imag_pred, imag_true)

        total_loss = total_mse

        if self.physics_weight > 0:
            mag_sq = real_pred ** 2 + imag_pred ** 2
            physics_penalty = torch.mean(F.relu(mag_sq - 1.0))
            total_loss = total_loss + self.physics_weight * physics_penalty

        metrics = {
            "total_loss": total_loss.item(),
            "mse_loss": total_mse.item(),
            "real_loss": real_mse.item(),
            "imag_loss": imag_mse.item(),
        }

        return total_loss, metrics


class CVAELoss(nn.Module):
    """
    CVAE Loss Function = Pattern Reconstruction Loss + KL Divergence.
    """

    def __init__(self, kl_weight: float = 1.0, recon_loss_type: str = "bce"):
        super(CVAELoss, self).__init__()
        self.kl_weight = kl_weight
        self.recon_loss_type = recon_loss_type.lower()

    def forward(
        self,
        recon_pattern: torch.Tensor,
        target_pattern: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            recon_pattern: (batch_size, 32) generated pattern.
            target_pattern: (batch_size, 32) true pattern.
            mu: (batch_size, latent_dim) latent mean.
            log_var: (batch_size, latent_dim) latent log variance.

        Returns:
            Tuple of (total_loss, recon_loss, kl_loss).
        """
        if self.recon_loss_type == "bce":
            recon_loss = F.binary_cross_entropy(recon_pattern, target_pattern, reduction="mean")
        else:
            recon_loss = F.mse_loss(recon_pattern, target_pattern, reduction="mean")

        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        total_loss = recon_loss + self.kl_weight * kl_loss
        return total_loss, recon_loss, kl_loss


class PhysicsInformedMSELoss(nn.Module):
    """
    Physics-Informed Mean Squared Error Loss for S11 prediction.
    Penalizes violation of passive electromagnetic energy conservation constraint |S11|^2 <= 1.
    """

    def __init__(self, physics_weight: float = 0.1):
        super(PhysicsInformedMSELoss, self).__init__()
        self.physics_weight = physics_weight
        self.mse = nn.MSELoss()

    def forward(self, pred_s11: torch.Tensor, target_s11: torch.Tensor) -> torch.Tensor:
        mse_loss = self.mse(pred_s11, target_s11)
        real_part = pred_s11[:, :201]
        imag_part = pred_s11[:, 201:]
        mag_sq = real_part ** 2 + imag_part ** 2

        unphysical_violation = F.relu(mag_sq - 1.0)
        physics_loss = torch.mean(unphysical_violation)
        return mse_loss + self.physics_weight * physics_loss
