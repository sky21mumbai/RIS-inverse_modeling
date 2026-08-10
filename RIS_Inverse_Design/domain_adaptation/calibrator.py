"""
Residual Domain Adaptation Calibrator for Sim2Real Shift Correction.

Learns residual mapping Delta_S11 = g(S11_sim) such that S11_meas = S11_sim + g(S11_sim).
"""

import torch
import torch.nn as nn


class DomainAdaptationCalibrator(nn.Module):
    """
    Residual Calibration Network mapping CST simulation to physical VNA measurements.
    """

    def __init__(self, input_dim: int = 402, hidden_dim: int = 128):
        super(DomainAdaptationCalibrator, self).__init__()
        self.residual_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, sim_s11: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sim_s11: (batch_size, 402) CST simulated S11.

        Returns:
            (batch_size, 402) Calibrated physical S11 response.
        """
        delta = self.residual_net(sim_s11)
        return sim_s11 + delta
