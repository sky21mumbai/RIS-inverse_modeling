"""
VNA Touchstone S1P Data Loader & Frequency Alignment Module.

Parses Vector Network Analyzer (VNA) Touchstone ASCII (.s1p) and CSV files,
interpolating complex S11 data onto the standard 4.0-20.0 GHz 201-point grid.
"""

import os
from typing import Tuple, Dict, Any, Optional
import numpy as np


class VNADataLoader:
    """
    Parses VNA Touchstone (.s1p) and CSV files.
    """

    def __init__(self, freq_start: float = 4.0, freq_end: float = 20.0, num_points: int = 201):
        self.freq_grid = np.linspace(freq_start, freq_end, num_points)

    def load_s1p(self, filepath: str) -> np.ndarray:
        """
        Parses Touchstone .s1p file and interpolates complex S11 response.

        Returns:
            (402,) float32 array [Real(S11), Imag(S11)].
        """
        freqs, reals, imags = [], [], []

        with open(filepath, "r") as f:
            for line in f:
                line_str = line.strip()
                if not line_str or line_str.startswith("#") or line_str.startswith("!"):
                    continue
                parts = line_str.split()
                if len(parts) >= 3:
                    try:
                        freq_ghz = float(parts[0])
                        # Touchstone frequency might be in Hz or GHz
                        if freq_ghz > 1e6:
                            freq_ghz = freq_ghz / 1e9
                        freqs.append(freq_ghz)
                        reals.append(float(parts[1]))
                        imags.append(float(parts[2]))
                    except ValueError:
                        continue

        freqs_arr = np.array(freqs)
        reals_arr = np.array(reals)
        imags_arr = np.array(imags)

        # Interpolate onto target 201-point frequency grid
        interp_real = np.interp(self.freq_grid, freqs_arr, reals_arr)
        interp_imag = np.interp(self.freq_grid, freqs_arr, imags_arr)

        return np.concatenate([interp_real, interp_imag]).astype(np.float32)

    def load_csv(self, filepath: str) -> np.ndarray:
        """Parses CSV measurement file containing columns: Frequency, Real, Imag."""
        import pandas as pd
        df = pd.read_csv(filepath)
        freqs = df.iloc[:, 0].values
        if freqs[0] > 1e6:
            freqs = freqs / 1e9
        reals = df.iloc[:, 1].values
        imags = df.iloc[:, 2].values

        interp_real = np.interp(self.freq_grid, freqs, reals)
        interp_imag = np.interp(self.freq_grid, freqs, imags)

        return np.concatenate([interp_real, interp_imag]).astype(np.float32)
