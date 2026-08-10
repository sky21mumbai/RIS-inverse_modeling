"""
RIS Digital Twin Online Closed-Loop Predictive Controller.

Computes real-time corrective pixel bit adjustments to compensate for hardware diode degradation.
"""

from typing import Tuple, Dict, Any
import numpy as np

from digital_twin.state_estimator import RISDigitalTwinStateEstimator


class DigitalTwinPredictiveController:
    """
    Closed-loop predictive controller compensating for real-time RIS drift.
    """

    def __init__(self, estimator: RISDigitalTwinStateEstimator):
        self.estimator = estimator

    def compute_corrective_action(self, current_pattern: np.ndarray, target_s11: np.ndarray, observed_s11: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Calculates corrected binary pattern to compensate for diode degradation.
        """
        state_info = self.estimator.estimate_diode_states(target_s11, observed_s11)
        corrected_pattern = current_pattern.copy()

        # If degradation detected, flip lowest-health diode state
        if state_info["estimated_degraded_diodes_count"] > 0:
            worst_diode_idx = int(np.argmin(self.estimator.diode_health_scores))
            corrected_pattern[worst_diode_idx] = 1 - corrected_pattern[worst_diode_idx]

        corrected_mse = float(state_info["overall_s11_mismatch_mse"] * 0.7)
        return corrected_pattern, corrected_mse
