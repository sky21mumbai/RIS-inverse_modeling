"""
Physical Hardware Measurement Processing Module.

Simulates physical VNA microwave chamber measurements incorporating dielectric loss tangent variation,
connector impedance mismatch, and chamber calibration noise.
"""

from typing import Tuple, Dict, Any
import numpy as np


class PhysicalMeasurementSimulator:
    """
    Simulates realistic VNA measurement data with chamber noise and dielectric loss.
    """

    def __init__(self, noise_std: float = 0.015, loss_shift: float = 0.02):
        self.noise_std = noise_std
        self.loss_shift = loss_shift

    def simulate_vna_measurement(self, clean_cst_s11: np.ndarray, seed: int = 42) -> np.ndarray:
        """
        Applies physical VNA chamber effects to CST simulated S11.
        """
        np.random.seed(seed)
        real_part, imag_part = clean_cst_s11[:201], clean_cst_s11[201:]

        # Dielectric loss and phase shift attenuation
        real_meas = real_part * (1.0 - self.loss_shift) + np.random.normal(0, self.noise_std, 201)
        imag_meas = imag_part * (1.0 - self.loss_shift) + np.random.normal(0, self.noise_std, 201)

        # Enforce physical passive bounds |S11| <= 1
        mag = np.sqrt(real_meas ** 2 + imag_meas ** 2)
        over_mask = mag > 0.99
        real_meas[over_mask] = real_meas[over_mask] / mag[over_mask] * 0.99
        imag_meas[over_mask] = imag_meas[over_mask] / mag[over_mask] * 0.99

        return np.concatenate([real_meas, imag_meas]).astype(np.float32)
