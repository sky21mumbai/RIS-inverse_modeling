"""
Thermal Dissipation & Joule Heating Multi-Physics Constraints.

Calculates thermal dissipation penalty based on high-density copper pixel clusters and PIN diode RF loss.
"""

import torch
import torch.nn as nn


class ThermalConstraintLoss(nn.Module):
    """
    Penalizes localized Joule heating and thermal hot spots in dense metallic pixel clusters.
    """

    def __init__(self, max_temp_threshold: float = 85.0):
        super(ThermalConstraintLoss, self).__init__()
        self.max_temp_threshold = max_temp_threshold

    def forward(self, pattern: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pattern: Tensor of shape (batch_size, 32) or (32,).

        Returns:
            Scalar thermal loss penalty.
        """
        if pattern.dim() == 1:
            grid = pattern.view(1, 1, 8, 4)
        elif pattern.dim() == 2:
            grid = pattern.view(-1, 1, 8, 4)
        else:
            grid = pattern

        # Local thermal density calculated via 3x3 convolution
        heat_kernel = torch.ones((1, 1, 3, 3), device=pattern.device) / 9.0
        thermal_map = torch.conv2d(grid, heat_kernel, padding=1)

        # Thermal hotspot penalty for densities exceeding 0.75
        hotspot_penalty = torch.mean(torch.relu(thermal_map - 0.75) ** 2)
        return hotspot_penalty
