"""
Mechanical Deformation & Strain Multi-Physics Constraints.

Calculates mechanical stress and bending stiffness asymmetry penalties across the dielectric substrate.
"""

import torch
import torch.nn as nn


class MechanicalConstraintLoss(nn.Module):
    """
    Penalizes mechanical structural asymmetry causing PCB warping or mechanical strain under bending.
    """

    def __init__(self, weight_asymmetry: float = 0.1):
        super(MechanicalConstraintLoss, self).__init__()
        self.weight_asymmetry = weight_asymmetry

    def forward(self, pattern: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pattern: Tensor of shape (batch_size, 32) or (32,).

        Returns:
            Scalar mechanical strain loss penalty.
        """
        if pattern.dim() == 1:
            grid = pattern.view(1, 1, 8, 4)
        elif pattern.dim() == 2:
            grid = pattern.view(-1, 1, 8, 4)
        else:
            grid = pattern

        # Left-right and top-bottom mass imbalance
        mass_top = torch.mean(grid[:, :, :4, :], dim=(1, 2, 3))
        mass_bottom = torch.mean(grid[:, :, 4:, :], dim=(1, 2, 3))
        mass_left = torch.mean(grid[:, :, :, :2], dim=(1, 2, 3))
        mass_right = torch.mean(grid[:, :, :, 2:], dim=(1, 2, 3))

        asym_y = torch.mean((mass_top - mass_bottom) ** 2)
        asym_x = torch.mean((mass_left - mass_right) ** 2)

        return self.weight_asymmetry * (asym_x + asym_y)
