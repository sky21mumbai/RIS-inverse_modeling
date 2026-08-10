"""
Physical RIS Prototype Experimental Measurement Protocol.

Defines substrate parameters, PIN diode equivalent circuits, VNA SOLT calibration procedures,
frequency sweep configurations, and measurement uncertainty models.
"""

from typing import Dict, Any, Tuple
import numpy as np


class PhysicalMeasurementProtocol:
    """
    Experimental protocol specification for RIS microwave chamber testing.
    """

    def __init__(self):
        self.substrate_spec = {
            "material": "Rogers F4B (PTFE Woven Glass)",
            "relative_permittivity_er": 2.65,
            "loss_tangent_tand": 0.0015,
            "thickness_h_mm": 1.5,
            "copper_cladding_um": 35.0,
        }

        self.pin_diode_spec = {
            "model": "MACOM MADP-000907-14020W",
            "state_on_resistance_ohm": 1.5,
            "state_off_capacitance_pf": 0.025,
            "forward_bias_voltage_v": 0.85,
            "reverse_bias_voltage_v": -5.0,
        }

        self.vna_sweep_spec = {
            "freq_start_ghz": 4.0,
            "freq_stop_ghz": 20.0,
            "num_points": 201,
            "if_bandwidth_khz": 10.0,
            "rf_power_dbm": 0.0,
            "calibration_method": "Full 2-Port SOLT (Short-Open-Load-Thru)",
        }

    def compute_measurement_uncertainty(self, s11_response: np.ndarray, vna_noise_floor_db: float = -60.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates 95% expanded measurement uncertainty bounds.

        Args:
            s11_response: (402,) float array [Real(S11), Imag(S11)].
            vna_noise_floor_db: VNA dynamic range noise floor in dB.

        Returns:
            Tuple of (uncertainty_real, uncertainty_imag).
        """
        real_part, imag_part = s11_response[:201], s11_response[201:]
        mag = np.sqrt(real_part ** 2 + imag_part ** 2)

        # Standard uncertainty formula for VNA transmission/reflection: u(mag) = 0.005 + 0.01 * mag + 10^(noise_floor / 20)
        u_mag = 0.005 + 0.01 * mag + 10.0 ** (vna_noise_floor_db / 20.0)

        # Expanded uncertainty k=2 (95% CI)
        u_expanded = u_mag * 2.0
        return u_expanded.astype(np.float32), u_expanded.astype(np.float32)
