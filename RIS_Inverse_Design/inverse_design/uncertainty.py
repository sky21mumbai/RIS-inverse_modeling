"""
Uncertainty Estimation Engine for RIS Inverse Design.

Estimates:
  1. Forward Prediction Epistemic Uncertainty via Monte Carlo Dropout (sigma_pred^2)
  2. CVAE Latent Sampling Aleatoric Uncertainty (sigma_z^2)
  3. Candidate Quality & Prediction Confidence Score C(y, condition) in [0, 1]
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor


class UncertaintyEstimator:
    """
    Computes candidate uncertainty and prediction confidence scores.
    """

    def __init__(
        self,
        cvae_model: RIS_CVAE,
        forward_predictor: ForwardPredictor,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.cvae = cvae_model.to(self.device)
        self.forward_model = forward_predictor.model.to(self.device)

    def estimate_uncertainty(
        self,
        binary_pattern: np.ndarray,
        target_s11: np.ndarray,
        mc_samples: int = 30,
    ) -> Dict[str, Any]:
        """
        Estimates prediction uncertainty and confidence for a binary candidate pattern.

        Args:
            binary_pattern: (32,) binary pattern array.
            target_s11: (402,) target S11 spectrum.
            mc_samples: Number of Monte Carlo stochastic passes (default 30).

        Returns:
            Dict containing pred_variance, latent_variance, confidence_score.
        """
        pat_tensor = torch.from_numpy(binary_pattern.astype(np.float32)).unsqueeze(0).to(self.device)
        cond_tensor = torch.from_numpy(target_s11.astype(np.float32)).unsqueeze(0).to(self.device)

        # 1. Latent Uncertainty from CVAE Encoder
        self.cvae.eval()
        with torch.no_grad():
            mu, logvar = self.cvae.encode(pat_tensor, cond_tensor)
            latent_var = float(torch.mean(torch.exp(logvar)).item())

        # 2. Forward Monte Carlo Dropout Prediction Variance
        self.forward_model.train()  # Enable dropout for Monte Carlo sampling
        stochastic_preds = []

        with torch.no_grad():
            for _ in range(mc_samples):
                p_out = self.forward_model(pat_tensor).cpu().numpy().flatten()
                stochastic_preds.append(p_out)

        mc_arr = np.array(stochastic_preds)  # (mc_samples, 402)
        mean_pred = np.mean(mc_arr, axis=0)
        pred_var = float(np.mean(np.var(mc_arr, axis=0)))

        # 3. Confidence Score Calculation in [0, 1]
        mse_err = float(np.mean((mean_pred - target_s11) ** 2))
        confidence_score = float(np.exp(- (mse_err / 0.05 + pred_var / 0.01)))

        return {
            "mean_prediction_mse": mse_err,
            "prediction_variance_mc": pred_var,
            "latent_variance_z": latent_var,
            "confidence_score": confidence_score,
        }
