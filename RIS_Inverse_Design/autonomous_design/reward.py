"""
Multi-Objective Reward Function for Autonomous RL RIS Topology Optimization.

Calculates composite reward:
  R = w1 * S11_match_score + w2 * bandwidth_score + w3 * fab_feasibility + w4 * confidence_score
"""

import numpy as np


class RISRewardCalculator:
    """
    Computes scalar reward value for generated binary RIS topology given target S11.
    """

    def __init__(
        self,
        weight_s11: float = 0.5,
        weight_bw: float = 0.2,
        weight_fab: float = 0.15,
        weight_conf: float = 0.15,
    ):
        self.weight_s11 = weight_s11
        self.weight_bw = weight_bw
        self.weight_fab = weight_fab
        self.weight_conf = weight_conf

    def compute_reward(self, pred_s11: np.ndarray, target_s11: np.ndarray, pattern: np.ndarray) -> float:
        """
        Args:
            pred_s11: (402,) predicted S11 spectrum.
            target_s11: (402,) target S11 spectrum.
            pattern: (32,) binary pattern.

        Returns:
            Scalar reward R in [0, 1].
        """
        # 1. S11 Matching Score
        mse = float(np.mean((pred_s11 - target_s11) ** 2))
        s11_score = float(np.exp(-mse / 0.05))

        # 2. Reflection Bandwidth Score (-10 dB)
        mags = np.sqrt(pred_s11[:201] ** 2 + pred_s11[201:] ** 2)
        bw_count = int(np.sum(mags <= 0.316))
        bw_score = float(bw_count / 201.0)

        # 3. Fabrication Feasibility Score (Penalty for isolated pixels)
        grid = pattern.reshape(8, 4)
        isolated = 0
        for r in range(8):
            for c in range(4):
                if grid[r, c] == 1:
                    n_cnt = 0
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 4:
                            n_cnt += grid[nr, nc]
                    if n_cnt == 0:
                        isolated += 1
        fab_score = float(np.exp(-isolated / 2.0))

        # 4. Confidence Score
        conf_score = float(np.exp(-mse / 0.02))

        reward = (
            self.weight_s11 * s11_score
            + self.weight_bw * bw_score
            + self.weight_fab * fab_score
            + self.weight_conf * conf_score
        )

        return reward
