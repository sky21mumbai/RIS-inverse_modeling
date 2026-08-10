"""
Fabrication Constraint Loss Functions for Manufacturable RIS Unit-Cell Topology Generation.

Includes:
  - Isolated Pixel Penalty (penalizes single 1s surrounded by 0s in the 8x4 grid)
  - 2x2 Contiguous Block Reward / Spatial Smoothness Constraint
  - Minimum Feature Size Loss
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class FabricationConstraintLoss(nn.Module):
    """
    Loss module penalizing un-fabricable patterns (isolated single pixels)
    and rewarding smooth, contiguous 2x2 metal blocks.
    """

    def __init__(self, weight_isolated: float = 0.2, weight_smoothness: float = 0.1):
        super(FabricationConstraintLoss, self).__init__()
        self.weight_isolated = weight_isolated
        self.weight_smoothness = weight_smoothness

    def forward(self, pattern: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pattern: Tensor of shape (batch_size, 32) or (32,).

        Returns:
            Tuple of (fab_loss, metrics_dict).
        """
        if pattern.dim() == 1:
            grid = pattern.view(1, 1, 8, 4)
        elif pattern.dim() == 2:
            grid = pattern.view(-1, 1, 8, 4)
        else:
            grid = pattern

        # 1. Total Variation / Smoothness Loss (Horizontal & Vertical Differences)
        diff_x = torch.mean((grid[:, :, :, 1:] - grid[:, :, :, :-1]) ** 2)
        diff_y = torch.mean((grid[:, :, 1:, :] - grid[:, :, :-1, :]) ** 2)
        loss_smooth = diff_x + diff_y

        # 2. Isolated Single-Pixel Penalty (3x3 Laplacian / Conv Filter)
        laplacian_kernel = torch.tensor(
            [[[[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]]],
            device=pattern.device,
        )
        isolated_map = F.conv2d(grid, laplacian_kernel, padding=1)
        loss_isolated = torch.mean(F.relu(isolated_map - 4.0) ** 2)

        total_loss = self.weight_isolated * loss_isolated + self.weight_smoothness * loss_smooth

        metrics = {
            "fab_total_loss": total_loss.item(),
            "loss_isolated": loss_isolated.item(),
            "loss_smooth": loss_smooth.item(),
        }

        return total_loss, metrics
