"""
Physics-Constrained Loss Functions for RIS Inverse Design Latent Optimization.

Includes:
  - S11 Reconstruction Loss (Complex MSE)
  - Soft Resonance Dip Frequency Location Error Loss
  - -10 dB Reflection Operating Bandwidth Matching Loss
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsConstrainedLoss(nn.Module):
    """
    Physics-Constrained Loss Module combining S11 spectrum reconstruction,
    resonance dip location matching, and -10 dB reflection operating bandwidth matching.
    """

    def __init__(
        self,
        weight_s11: float = 1.0,
        weight_resonance: float = 0.5,
        weight_bandwidth: float = 0.3,
        db_threshold: float = 0.316,  # -10 dB = 10^(-10/20) ≈ 0.3162
    ):
        super(PhysicsConstrainedLoss, self).__init__()
        self.weight_s11 = weight_s11
        self.weight_resonance = weight_resonance
        self.weight_bandwidth = weight_bandwidth
        self.db_threshold = db_threshold

        self.mse = nn.MSELoss()

    def forward(self, pred_s11: torch.Tensor, target_s11: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred_s11: (batch_size, 402) predicted S11 response.
            target_s11: (batch_size, 402) target S11 response.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        # 1. S11 Reconstruction Loss
        loss_s11 = self.mse(pred_s11, target_s11)

        real_p, imag_p = pred_s11[:, :201], pred_s11[:, 201:]
        real_t, imag_t = target_s11[:, :201], target_s11[:, 201:]

        mag_p = torch.sqrt(real_p ** 2 + imag_p ** 2 + 1e-8)
        mag_t = torch.sqrt(real_t ** 2 + imag_t ** 2 + 1e-8)

        # 2. Differentiable Soft Resonance Dip Frequency Loss
        tau = 0.05
        soft_pred_dip_idx = torch.sum(
            F.softmax(-mag_p / tau, dim=1) * torch.arange(201, device=pred_s11.device).float(), dim=1
        )
        soft_target_dip_idx = torch.sum(
            F.softmax(-mag_t / tau, dim=1) * torch.arange(201, device=pred_s11.device).float(), dim=1
        )
        loss_resonance = F.mse_loss(soft_pred_dip_idx, soft_target_dip_idx) / 201.0

        # 3. -10 dB Operating Bandwidth Mask Matching Loss
        mask_t = (mag_t <= self.db_threshold).float()
        mask_p_soft = torch.sigmoid((self.db_threshold - mag_p) * 20.0)
        loss_bandwidth = F.mse_loss(mask_p_soft, mask_t)

        total_loss = (
            self.weight_s11 * loss_s11
            + self.weight_resonance * loss_resonance
            + self.weight_bandwidth * loss_bandwidth
        )

        metrics = {
            "total_loss": total_loss.item(),
            "loss_s11": loss_s11.item(),
            "loss_resonance": loss_resonance.item(),
            "loss_bandwidth": loss_bandwidth.item(),
        }

        return total_loss, metrics
