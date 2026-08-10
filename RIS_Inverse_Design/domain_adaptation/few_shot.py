"""
Few-Shot Domain Adaptation Fine-Tuning Module.

Fine-tunes the Forward Predictor model on small sets of physical VNA measurements (10-50 samples).
"""

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from domain_adaptation.calibrator import DomainAdaptationCalibrator


class FewShotDomainAdapter:
    """
    Executes few-shot fine-tuning using physical measurement samples.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.calibrator = DomainAdaptationCalibrator(402, 128).to(device)

    def fit(self, sim_s11_batch: np.ndarray, meas_s11_batch: np.ndarray, epochs: int = 40, lr: float = 1e-3) -> float:
        """
        Fine-tunes calibrator on N physical VNA measurement samples.

        Args:
            sim_s11_batch: (N, 402) CST simulated S11 batch.
            meas_s11_batch: (N, 402) VNA measured S11 batch.
            epochs: Retraining epoch count.
            lr: Learning rate.

        Returns:
            Final training MSE loss after calibration.
        """
        sim_t = torch.from_numpy(sim_s11_batch.astype(np.float32)).to(self.device)
        meas_t = torch.from_numpy(meas_s11_batch.astype(np.float32)).to(self.device)

        optimizer = optim.Adam(self.calibrator.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.calibrator.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            calibrated = self.calibrator(sim_t)
            loss = criterion(calibrated, meas_t)
            loss.backward()
            optimizer.step()

        return float(loss.item())

    def calibrate(self, sim_s11: np.ndarray) -> np.ndarray:
        """Applies learned Sim2Real calibration to simulated S11."""
        self.calibrator.eval()
        with torch.no_grad():
            s_t = torch.from_numpy(sim_s11.astype(np.float32)).to(self.device)
            if s_t.dim() == 1:
                s_t = s_t.unsqueeze(0)
            cal_t = self.calibrator(s_t)
            return cal_t.cpu().numpy().squeeze()
