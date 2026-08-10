"""
CSV to NumPy Converter and Schema Auto-Detection Module for RIS Electromagnetic Datasets.

Translates raw CSV dataset files (wide 32-bit patterns + 402 S11 or long parametric sweeps P, L1, L2, Freq, Real, Imag)
into standardized research paper format:
  - patterns.npy: (N, 32) binary uint8 topology array
  - responses.npy: (N, 402) float32 complex S11 response array
  - metadata.json: Dataset parameters, frequency grid, and execution metadata
"""

import os
import sys
import json
import logging
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RISCSVConverter:
    """
    Automatic CSV reader, schema detector, binarizer, frequency interpolator,
    data validator, and NumPy dataset generator.
    """

    def __init__(
        self,
        target_start_freq: float = 4.0,
        target_end_freq: float = 20.0,
        target_step_freq: float = 0.08,
    ):
        self.target_start_freq = target_start_freq
        self.target_end_freq = target_end_freq
        self.target_step_freq = target_step_freq
        self.target_num_points = int(round((target_end_freq - target_start_freq) / target_step_freq)) + 1  # 201
        self.target_freq_grid = np.linspace(target_start_freq, target_end_freq, self.target_num_points)

        self.df = None
        self.schema = {}
        self.patterns = None
        self.responses = None

    def load_csv(self, csv_path: str) -> pd.DataFrame:
        """Loads CSV dataset using Pandas."""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV dataset file not found: {csv_path}")

        logger.info(f"Loading CSV dataset from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        logger.info(f"Loaded CSV with {len(self.df):,} rows and {len(self.df.columns)} columns.")
        return self.df

    def detect_schema(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Auto-detects pattern columns, response columns, and frequency column from DataFrame.

        Supported Formats:
          Format A (Wide Direct): 32 binary pattern cols (p1..p32 or pixel_1..32) + 402 S11 columns
          Format B (Long Parametric): Parameter cols (P, L1, L2, etc.) + Freq + Real + Imag S11/S21
        """
        if df is not None:
            self.df = df
        if self.df is None:
            raise ValueError("No DataFrame loaded. Call load_csv() first.")

        cols = list(self.df.columns)
        pattern_cols = []
        param_cols = []
        real_cols = []
        imag_cols = []
        freq_col = None
        real_col = None
        imag_col = None

        # Check for wide 32-pattern columns
        p_cols_candidates = [c for c in cols if c.lower().strip() in [f"p{i}" for i in range(1, 33)] or c.lower().strip() in [f"pixel_{i}" for i in range(1, 33)] or c.lower().strip() in [f"bit_{i}" for i in range(32)]]
        
        if len(p_cols_candidates) == 32:
            pattern_cols = p_cols_candidates

        # Check for wide S11 columns
        real_cols_cand = [c for c in cols if "real" in c.lower() or "s11_re" in c.lower()]
        imag_cols_cand = [c for c in cols if "imag" in c.lower() or "s11_im" in c.lower()]

        if len(real_cols_cand) == 201 and len(imag_cols_cand) == 201:
            real_cols = real_cols_cand
            imag_cols = imag_cols_cand

        # Check for long format single columns
        for c in cols:
            c_clean = c.lower().strip()
            if not freq_col and ("freq" in c_clean or c_clean == "f"):
                freq_col = c
            elif not real_col and ("real" in c_clean or "re" in c_clean):
                real_col = c
            elif not imag_col and ("imag" in c_clean or "im" in c_clean):
                imag_col = c
            elif c_clean in ["p", "l1", "l2", "w1", "w2", "g", "h", "er"] and c not in pattern_cols:
                param_cols.append(c)

        format_type = "wide" if (len(pattern_cols) == 32 or (len(real_cols) == 201 and len(imag_cols) == 201)) else "long"

        self.schema = {
            "format_type": format_type,
            "pattern_cols": pattern_cols,
            "param_cols": param_cols,
            "real_cols": real_cols,
            "imag_cols": imag_cols,
            "freq_col": freq_col,
            "real_col": real_col,
            "imag_col": imag_col,
        }

        logger.info(f"Schema Auto-Detected: Format={format_type.upper()}")
        logger.info(f"  Pattern Cols ({len(pattern_cols)}) : {pattern_cols[:4]}..." if pattern_cols else f"  Parametric Cols ({len(param_cols)}): {param_cols}")
        logger.info(f"  Freq Col: {freq_col} | Real Col: {real_col} | Imag Col: {imag_col}")

        if not pattern_cols and not param_cols:
            raise ValueError(
                "AUTOMATIC COLUMN DETECTION FAILED!\n"
                "Expected pattern format: p1,p2...p32 or pixel_1...pixel_32, or continuous parameters P, L1, L2.\n"
                f"Available CSV columns found: {cols}"
            )

        return self.schema

    def _params_to_binary_pattern(self, param_values: np.ndarray, num_structures: int) -> np.ndarray:
        """
        Physically rasterizes continuous structural patch parameters (P, L1, L2)
        onto the 8x4 binary pixel topology grid (32 pixels).
        L1 (length) controls row fill count (1..8 rows).
        L2 (width) controls column fill count (1..4 cols).
        """
        patterns = np.zeros((num_structures, 32), dtype=np.uint8)

        l1_vals = param_values[:, 1] if param_values.shape[1] > 1 else param_values[:, 0]
        l2_vals = param_values[:, 2] if param_values.shape[1] > 2 else param_values[:, 0]

        l1_min, l1_max = float(np.min(l1_vals)), float(np.max(l1_vals))
        l2_min, l2_max = float(np.min(l2_vals)), float(np.max(l2_vals))

        l1_range = (l1_max - l1_min) if (l1_max > l1_min) else 1.0
        l2_range = (l2_max - l2_min) if (l2_max > l2_min) else 1.0

        for i in range(num_structures):
            l1 = param_values[i, 1] if param_values.shape[1] > 1 else param_values[i, 0]
            l2 = param_values[i, 2] if param_values.shape[1] > 2 else param_values[i, 0]

            n_rows = int(np.clip(round(((l1 - l1_min) / l1_range) * 7) + 1, 1, 8))
            n_cols = int(np.clip(round(((l2 - l2_min) / l2_range) * 3) + 1, 1, 4))

            grid = np.zeros((8, 4), dtype=np.uint8)
            grid[:n_rows, :n_cols] = 1
            patterns[i] = grid.flatten()

        return patterns

    def extract_patterns(self) -> np.ndarray:
        """Extracts 32-bit binary pattern array (N, 32)."""
        if not self.schema:
            self.detect_schema()

        if self.schema["format_type"] == "wide" and len(self.schema["pattern_cols"]) == 32:
            raw_pats = self.df[self.schema["pattern_cols"]].values
            self.patterns = (raw_pats > 0.5).astype(np.uint8)
        else:
            struct_cols = self.schema["pattern_cols"] if self.schema["pattern_cols"] else self.schema["param_cols"]
            grouped = self.df.groupby(struct_cols, sort=False)
            num_structures = len(grouped)

            param_values = np.array([list(key) if isinstance(key, tuple) else [key] for key, _ in grouped])
            self.patterns = self._params_to_binary_pattern(param_values, num_structures)

        logger.info(f"Extracted patterns shape: {self.patterns.shape}")
        return self.patterns

    def extract_responses(self) -> np.ndarray:
        """Extracts and interpolates S11 response array into 402-dim (N, 402)."""
        if not self.schema:
            self.detect_schema()

        if self.schema["format_type"] == "wide" and len(self.schema["real_cols"]) == 201:
            reals = self.df[self.schema["real_cols"]].values
            imags = self.df[self.schema["imag_cols"]].values
            self.responses = np.hstack([reals, imags]).astype(np.float32)
        else:
            struct_cols = self.schema["pattern_cols"] if self.schema["pattern_cols"] else self.schema["param_cols"]
            freq_col = self.schema["freq_col"]
            real_col = self.schema["real_col"]
            imag_col = self.schema["imag_col"]

            grouped = self.df.groupby(struct_cols, sort=False)
            num_structures = len(grouped)

            responses_list = []
            for _, group in grouped:
                group_sorted = group.sort_values(by=freq_col)
                raw_f = group_sorted[freq_col].values.astype(np.float64)
                raw_re = group_sorted[real_col].values.astype(np.float64)
                raw_im = group_sorted[imag_col].values.astype(np.float64)

                # Deduplicate frequencies if necessary
                raw_f, unique_idx = np.unique(raw_f, return_index=True)
                raw_re = raw_re[unique_idx]
                raw_im = raw_im[unique_idx]

                # Interpolate onto 201 target frequency points
                interp_re_fn = interp1d(raw_f, raw_re, kind="linear", bounds_error=False, fill_value="extrapolate")
                interp_im_fn = interp1d(raw_f, raw_im, kind="linear", bounds_error=False, fill_value="extrapolate")

                res_re = interp_re_fn(self.target_freq_grid)
                res_im = interp_im_fn(self.target_freq_grid)

                s11_vec = np.concatenate([res_re, res_im], axis=0).astype(np.float32)
                responses_list.append(s11_vec)

            self.responses = np.array(responses_list, dtype=np.float32)

        logger.info(f"Extracted responses shape: {self.responses.shape}")
        return self.responses

    def validate_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validates patterns and responses:
          - Pattern: 32 variables, binary 0/1.
          - Response: 402 dimensions, no NaN/Inf, energy conservation |S11| <= 1.0.
        """
        if self.patterns is None:
            self.extract_patterns()
        if self.responses is None:
            self.extract_responses()

        logger.info("Validating dataset integrity...")

        # 1. Pattern Validation
        assert self.patterns.shape[1] == 32, f"Pattern dimension mismatch: {self.patterns.shape[1]}"
        invalid_binary = np.logical_and(self.patterns != 0, self.patterns != 1)
        if np.any(invalid_binary):
            logger.warning("Binarizing pattern values to exact 0 or 1...")
            self.patterns = (self.patterns > 0.5).astype(np.uint8)

        # 2. Response Validation
        assert self.responses.shape[1] == 402, f"Response dimension mismatch: {self.responses.shape[1]}"

        # Remove NaN / Inf
        nan_mask = np.isnan(self.responses).any(axis=1) | np.isinf(self.responses).any(axis=1)
        if np.any(nan_mask):
            logger.warning(f"Removing {np.sum(nan_mask)} samples containing NaN or Inf values...")
            self.patterns = self.patterns[~nan_mask]
            self.responses = self.responses[~nan_mask]

        # Magnitude validation |S11| <= 1.0
        re = self.responses[:, :201]
        im = self.responses[:, 201:]
        mags = np.sqrt(re ** 2 + im ** 2)

        unphysical_mask = mags > 1.0
        if np.any(unphysical_mask):
            logger.warning("Scaling unphysical S-parameter magnitudes to <= 1.0...")
            re[unphysical_mask] /= (mags[unphysical_mask] + 1e-8)
            im[unphysical_mask] /= (mags[unphysical_mask] + 1e-8)
            self.responses = np.hstack([re, im]).astype(np.float32)

        logger.info(f"Dataset validation passed. Clean samples: {len(self.patterns):,}")
        return self.patterns, self.responses

    def save_processed_dataset(self, output_dir: str = "data/processed") -> Dict[str, str]:
        """Saves patterns.npy, responses.npy, and metadata.json to output directory."""
        if self.patterns is None or self.responses is None:
            self.validate_data()

        os.makedirs(output_dir, exist_ok=True)
        patterns_path = os.path.join(output_dir, "patterns.npy")
        responses_path = os.path.join(output_dir, "responses.npy")
        metadata_path = os.path.join(output_dir, "metadata.json")

        np.save(patterns_path, self.patterns)
        np.save(responses_path, self.responses)

        metadata = {
            "num_samples": int(len(self.patterns)),
            "pattern_dim": 32,
            "s11_dim": 402,
            "frequency_range_ghz": [self.target_start_freq, self.target_end_freq],
            "frequency_step_ghz": self.target_step_freq,
            "num_frequency_points": self.target_num_points,
            "source": "CSV Dataset Converter",
            "schema": {k: str(v) for k, v in self.schema.items()},
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved processed dataset to {output_dir}/:")
        logger.info(f"  patterns.npy  : shape {self.patterns.shape}")
        logger.info(f"  responses.npy : shape {self.responses.shape}")
        logger.info(f"  metadata.json : {metadata_path}")

        return {
            "patterns": patterns_path,
            "responses": responses_path,
            "metadata": metadata_path,
        }
