"""
Electromagnetic Response Preprocessing and Normalization Pipeline.

Implements S11Scaler using scikit-learn StandardScaler to fit, transform,
inverse_transform, and save/load scaling parameters for complex S11 responses.
"""

import os
from typing import Optional, Union, Tuple
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import joblib


class S11Scaler:
    """
    StandardScaler wrapper for 402-dimensional S11 EM response vectors (Real + Imaginary components).
    """

    def __init__(self, save_dir: str = "data/processed/scalers"):
        self.save_dir = save_dir
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, responses: np.ndarray) -> "S11Scaler":
        """Fits StandardScaler on (N, 402) S11 response array."""
        responses = np.asarray(responses, dtype=np.float32)
        self.scaler.fit(responses)
        self.is_fitted = True
        return self

    def transform(self, responses: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Normalizes S11 responses."""
        if not self.is_fitted:
            raise ValueError("Scaler is not fitted yet. Call fit() or load_scaler() first.")

        is_torch = isinstance(responses, torch.Tensor)
        device = responses.device if is_torch else None
        arr = responses.detach().cpu().numpy() if is_torch else np.asarray(responses, dtype=np.float32)

        scaled_arr = self.scaler.transform(arr).astype(np.float32)
        return torch.from_numpy(scaled_arr).to(device) if is_torch else scaled_arr

    def fit_transform(self, responses: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Fits scaler and transforms responses."""
        is_torch = isinstance(responses, torch.Tensor)
        arr = responses.detach().cpu().numpy() if is_torch else np.asarray(responses, dtype=np.float32)
        self.fit(arr)
        return self.transform(responses)

    def inverse_transform(self, scaled_responses: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Reverts normalized S11 responses back to original scale."""
        if not self.is_fitted:
            raise ValueError("Scaler is not fitted yet. Call fit() or load_scaler() first.")

        is_torch = isinstance(scaled_responses, torch.Tensor)
        device = scaled_responses.device if is_torch else None
        arr = scaled_responses.detach().cpu().numpy() if is_torch else np.asarray(scaled_responses, dtype=np.float32)

        orig_arr = self.scaler.inverse_transform(arr).astype(np.float32)
        return torch.from_numpy(orig_arr).to(device) if is_torch else orig_arr

    def save_scaler(self, filename: str = "s11_scaler.joblib") -> str:
        """Saves fitted scaler to file."""
        os.makedirs(self.save_dir, exist_ok=True)
        filepath = os.path.join(self.save_dir, filename)
        joblib.dump(self.scaler, filepath)
        print(f"✓ Saved S11Scaler to {filepath}")
        return filepath

    def load_scaler(self, filename: str = "s11_scaler.joblib") -> "S11Scaler":
        """Loads fitted scaler from file."""
        filepath = os.path.join(self.save_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Scaler file not found at {filepath}")
        self.scaler = joblib.load(filepath)
        self.is_fitted = True
        print(f"✓ Loaded S11Scaler from {filepath}")
        return self
