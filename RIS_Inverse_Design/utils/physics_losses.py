"""
Physics-Aware Electromagnetic Loss Functions for Forward Predictor.

Includes:
  - Complex S11 MSE Loss
  - Reflection Magnitude Loss (|S11|)
  - Resonance Dip Frequency Location and Depth Error Loss
  - Energy Conservation Penalty (|S11|^2 <= 1.0)
  - Combined Physics-Informed Loss Module
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedPhysicsLoss(nn.Module):
    """
    Combined Physics-Aware Electromagnetic Loss Function for S11 spectrum prediction.
    """

    def __init__(
        self,
        weight_complex: float = 1.0,
        weight_mag: float = 0.5,
        weight_resonance: float = 0.2,
        weight_energy: float = 0.1,
    ):
        super(CombinedPhysicsLoss, self).__init__()
        self.weight_complex = weight_complex
        self.weight_mag = weight_mag
        self.weight_resonance = weight_resonance
        self.weight_energy = weight_energy

        self.mse = nn.MSELoss()

    def forward(self, pred_s11: torch.Tensor, target_s11: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred_s11: (batch_size, 402) predicted Real [0:201] and Imaginary [201:402] S11.
            target_s11: (batch_size, 402) true Real [0:201] and Imaginary [201:402] S11.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        # 1. Complex S11 MSE Loss
        l_complex = self.mse(pred_s11, target_s11)

        real_pred, imag_pred = pred_s11[:, :201], pred_s11[:, 201:]
        real_true, imag_true = target_s11[:, :201], target_s11[:, 201:]

        # 2. Magnitude Loss (|S11|)
        mag_pred = torch.sqrt(real_pred ** 2 + imag_pred ** 2 + 1e-8)
        mag_true = torch.sqrt(real_true ** 2 + imag_true ** 2 + 1e-8)
        l_mag = self.mse(mag_pred, mag_true)

        # 3. Resonance Frequency Dip Location Error
        min_target_indices = torch.argmin(mag_true, dim=1)  # (batch_size,)
        batch_idx = torch.arange(pred_s11.size(0), device=pred_s11.device)

        # Extract predicted magnitude at target dip index
        mag_pred_at_target_dip = mag_pred[batch_idx, min_target_indices]
        mag_true_at_target_dip = mag_true[batch_idx, min_target_indices]
        l_res_depth = self.mse(mag_pred_at_target_dip, mag_true_at_target_dip)

        # Soft argmin for differentiable resonance frequency dip estimation
        tau = 0.05
        soft_pred_idx = torch.sum(F.softmax(-mag_pred / tau, dim=1) * torch.arange(201, device=pred_s11.device).float(), dim=1)
        soft_true_idx = min_target_indices.float()
        l_res_freq = F.l1_loss(soft_pred_idx, soft_true_idx) / 201.0

        l_resonance = l_res_depth + l_res_freq

        # 4. Energy Conservation Penalty (|S11|^2 <= 1.0)
        l_energy = torch.mean(F.relu(mag_pred ** 2 - 1.0))

        # Total Loss
        total_loss = (
            self.weight_complex * l_complex
            + self.weight_mag * l_mag
            + self.weight_resonance * l_resonance
            + self.weight_energy * l_energy
        )

        metrics = {
            "total_loss": total_loss.item(),
            "l_complex": l_complex.item(),
            "l_mag": l_mag.item(),
            "l_resonance": l_resonance.item(),
            "l_energy": l_energy.item(),
        }

        return total_loss, metrics
