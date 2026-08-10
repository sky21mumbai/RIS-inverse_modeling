"""
CST S-Parameter Data Extraction and Validation Module.
Parses Touchstone (.s1p / .s2p) or ASCII S11 exported response files, handles frequency grid interpolation,
validates against missing data, and sanitizes NaN/Inf anomalies to output 402-dimensional vectors (Real & Imaginary).
"""

import os
from typing import Tuple, Dict, Any, Optional
import numpy as np
from scipy.interpolate import interp1d


class SParameterExtractor:
    """
    Parses, validates, interpolates, and extracts S-parameter Touchstone files.
    Standard output: 402-dimensional vector (201 Real + 201 Imaginary S11 values across 4.0-20.0 GHz at 0.08 GHz step).
    """

    def __init__(self, start_freq: float = 4.0, end_freq: float = 20.0, step_freq: float = 0.08):
        self.start_freq = start_freq
        self.end_freq = end_freq
        self.step_freq = step_freq
        self.num_points = int(round((end_freq - start_freq) / step_freq)) + 1  # 201
        self.target_freq_grid = np.linspace(start_freq, end_freq, self.num_points)

    def parse_s1p_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parses a Touchstone .s1p or ASCII file containing frequency, Real(S11), Imag(S11) or Mag/Phase.

        Args:
            filepath: Path to .s1p or .txt file.

        Returns:
            Tuple of (target_freq_grid (201,), s11_402_vector (402,)).
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Touchstone file not found: {filepath}")

        freqs, re_list, im_list = [], [], []

        format_type = "RI"  # Default Real-Imaginary
        freq_unit_scale = 1.0  # Default GHz

        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("!"):
                    continue

                if line.startswith("#"):
                    tokens = line.upper().split()
                    if "GHZ" in tokens:
                        freq_unit_scale = 1.0
                    elif "MHZ" in tokens:
                        freq_unit_scale = 1e-3
                    elif "HZ" in tokens:
                        freq_unit_scale = 1e-9

                    if "MA" in tokens:
                        format_type = "MA"  # Magnitude-Angle
                    elif "DB" in tokens:
                        format_type = "DB"  # dB-Angle
                    elif "RI" in tokens:
                        format_type = "RI"  # Real-Imaginary
                    continue

                parts = line.split()
                if len(parts) >= 3:
                    try:
                        f_val = float(parts[0]) * freq_unit_scale
                        val1 = float(parts[1])
                        val2 = float(parts[2])

                        if format_type == "RI":
                            re = val1
                            im = val2
                        elif format_type == "MA":
                            mag = val1
                            deg = np.radians(val2)
                            re = mag * np.cos(deg)
                            im = mag * np.sin(deg)
                        elif format_type == "DB":
                            mag = 10.0 ** (val1 / 20.0)
                            deg = np.radians(val2)
                            re = mag * np.cos(deg)
                            im = mag * np.sin(deg)
                        else:
                            re, im = val1, val2

                        freqs.append(f_val)
                        re_list.append(re)
                        im_list.append(im)
                    except ValueError:
                        continue

        if len(freqs) == 0:
            raise ValueError(f"No valid S-parameter data records found in {filepath}")

        raw_freqs = np.array(freqs, dtype=np.float64)
        raw_re = np.array(re_list, dtype=np.float64)
        raw_im = np.array(im_list, dtype=np.float64)

        # Process and interpolate onto target 201-point frequency grid
        s11_402 = self.interpolate_and_validate(raw_freqs, raw_re, raw_im)
        return self.target_freq_grid, s11_402

    def interpolate_and_validate(
        self, raw_freqs: np.ndarray, raw_re: np.ndarray, raw_im: np.ndarray
    ) -> np.ndarray:
        """
        Validates raw frequency points, performs interpolation to exact 201-point grid,
        detects missing coverage, and sanitizes NaN/Inf anomalies.

        Args:
            raw_freqs: Measured/Simulated frequency array in GHz.
            raw_re: Measured Real(S11) array.
            raw_im: Measured Imag(S11) array.

        Returns:
            Sanitized (402,) float32 S11 response array.
        """
        # 1. Check coverage
        if raw_freqs.min() > self.start_freq or raw_freqs.max() < self.end_freq:
            logger.warning(
                f"Raw frequency range [{raw_freqs.min():.2f}, {raw_freqs.max():.2f}] GHz does not fully cover target "
                f"[{self.start_freq:.2f}, {self.end_freq:.2f}] GHz. Extrapolation will be applied."
            )

        # Sort frequencies
        sort_idx = np.argsort(raw_freqs)
        raw_freqs = raw_freqs[sort_idx]
        raw_re = raw_re[sort_idx]
        raw_im = raw_im[sort_idx]

        # Deduplicate frequencies if needed
        raw_freqs, unique_indices = np.unique(raw_freqs, return_index=True)
        raw_re = raw_re[unique_indices]
        raw_im = raw_im[unique_indices]

        # 2. Interpolate onto 201 target points
        interp_re_fn = interp1d(raw_freqs, raw_re, kind="linear", bounds_error=False, fill_value="extrapolate")
        interp_im_fn = interp1d(raw_freqs, raw_im, kind="linear", bounds_error=False, fill_value="extrapolate")

        interp_re = interp_re_fn(self.target_freq_grid)
        interp_im = interp_im_fn(self.target_freq_grid)

        # 3. Detect and sanitize NaN / Inf values
        if np.isnan(interp_re).any() or np.isnan(interp_im).any() or np.isinf(interp_re).any() or np.isinf(interp_im).any():
            logger.warning("NaN or Inf detected in S-parameter data. Imputing values...")
            interp_re = np.nan_to_num(interp_re, nan=0.0, posinf=1.0, neginf=-1.0)
            interp_im = np.nan_to_num(interp_im, nan=0.0, posinf=1.0, neginf=-1.0)

        # 4. Energy Conservation Sanitization (|S11| <= 1.0)
        mag = np.sqrt(interp_re ** 2 + interp_im ** 2)
        unphysical_idx = mag > 1.0
        if np.any(unphysical_idx):
            interp_re[unphysical_idx] /= (mag[unphysical_idx] + 1e-8)
            interp_im[unphysical_idx] /= (mag[unphysical_idx] + 1e-8)

        s11_402 = np.concatenate([interp_re, interp_im], axis=0).astype(np.float32)
        assert s11_402.shape == (402,), f"Output dimension mismatch: expected (402,), got {s11_402.shape}"
        return s11_402
