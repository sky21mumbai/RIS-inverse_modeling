"""
Combined Multi-Physics Loss Engine.

Combines EM Spectrum Reconstruction MSE + Thermal Heating Loss + Mechanical Strain Loss + Fabrication Constraints.
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn

from utils.physics_constraints import PhysicsConstrainedLoss
from utils.fabrication_constraints import FabricationConstraintLoss
from multi_physics.thermal import ThermalConstraintLoss
from multi_physics.mechanical import MechanicalConstraintLoss


class CombinedMultiPhysicsLoss(nn.Module):
    """
    Multi-Physics Loss Module for Comprehensive RIS Optimization.
    """

    def __init__(
        self,
        weight_em: float = 1.0,
        weight_fab: float = 0.2,
        weight_thermal: float = 0.15,
        weight_mechanical: float = 0.1,
    ):
        super(CombinedMultiPhysicsLoss, self).__init__()
        self.weight_em = weight_em
        self.weight_fab = weight_fab
        self.weight_thermal = weight_thermal
        self.weight_mechanical = weight_mechanical

        self.em_loss_fn = PhysicsConstrainedLoss()
        self.fab_loss_fn = FabricationConstraintLoss()
        self.thermal_loss_fn = ThermalConstraintLoss()
        self.mechanical_loss_fn = MechanicalConstraintLoss()

    def forward(
        self, pred_s11: torch.Tensor, target_s11: torch.Tensor, pattern: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            pred_s11: (batch, 402) predicted S11.
            target_s11: (batch, 402) target S11.
            pattern: (batch, 32) binary topology.

        Returns:
            Tuple of (total_multiphysics_loss, metrics_dict).
        """
        em_loss, _ = self.em_loss_fn(pred_s11, target_s11)
        fab_loss, _ = self.fab_loss_fn(pattern)
        thermal_loss = self.thermal_loss_fn(pattern)
        mech_loss = self.mechanical_loss_fn(pattern)

        total_loss = (
            self.weight_em * em_loss
            + self.weight_fab * fab_loss
            + self.weight_thermal * thermal_loss
            + self.weight_mechanical * mech_loss
        )

        metrics = {
            "total_multiphysics_loss": total_loss.item(),
            "em_loss": em_loss.item(),
            "fab_loss": fab_loss.item(),
            "thermal_loss": thermal_loss.item(),
            "mechanical_loss": mech_loss.item(),
        }

        return total_loss, metrics
