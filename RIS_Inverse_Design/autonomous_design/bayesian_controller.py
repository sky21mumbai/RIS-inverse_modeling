"""
Bayesian Uncertainty-Aware Autonomous Controller.

Calculates Bayesian epistemic & aleatoric uncertainty penalties using MC-Dropout ensemble passes
and combines them into a confidence-aware PPO reward function:
  Reward = Accuracy + Diversity + Fabrication_Feasibility + Confidence - lambda_unc * Uncertainty_Penalty
"""

import numpy as np
import torch

from autonomous_design.reward import RISRewardCalculator


class BayesianUncertaintyRewardCalculator(RISRewardCalculator):
    """
    Extends multi-objective reward function with Bayesian uncertainty penalties.
    """

    def __init__(self, weight_unc_penalty: float = 0.2):
        super().__init__()
        self.weight_unc_penalty = weight_unc_penalty

    def compute_bayesian_reward(
        self,
        pred_s11: np.ndarray,
        target_s11: np.ndarray,
        pattern: np.ndarray,
        ensemble_std: float,
    ) -> float:
        """
        Computes uncertainty-aware reward value.
        """
        base_reward = self.compute_reward(pred_s11, target_s11, pattern)
        unc_penalty = float(np.clip(ensemble_std / 0.05, 0.0, 1.0))
        return float(np.clip(base_reward - self.weight_unc_penalty * unc_penalty, 0.0, 1.0))
