"""
Evaluation metrics for S11 spectrum prediction and topology similarity.
"""

from typing import Dict
import numpy as np


def compute_s11_metrics(pred_s11: np.ndarray, target_s11: np.ndarray) -> Dict[str, float]:
    """
    Computes MSE, MAE, Max Error, Real-part MSE, and Imag-part MSE.

    Args:
        pred_s11: (402,) or (N, 402) predicted S11 vector.
        target_s11: (402,) or (N, 402) ground truth S11 vector.

    Returns:
        Dict of computed evaluation metrics.
    """
    pred_s11 = np.asarray(pred_s11, dtype=np.float32)
    target_s11 = np.asarray(target_s11, dtype=np.float32)

    diff = pred_s11 - target_s11
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))

    re_pred, im_pred = pred_s11[..., :201], pred_s11[..., 201:]
    re_true, im_true = target_s11[..., :201], target_s11[..., 201:]

    real_mse = float(np.mean((re_pred - re_true) ** 2))
    imag_mse = float(np.mean((im_pred - im_true) ** 2))

    return {
        "mse": mse,
        "mae": mae,
        "max_error": max_err,
        "real_mse": real_mse,
        "imag_mse": imag_mse,
    }


def compute_topology_similarity(pat1: np.ndarray, pat2: np.ndarray) -> Dict[str, float]:
    """
    Computes pixel match accuracy and Hamming distance between two 32-bit RIS patterns.

    Args:
        pat1: (32,) binary array.
        pat2: (32,) binary array.

    Returns:
        Dict with 'pixel_accuracy' and 'hamming_distance'.
    """
    pat1 = np.asarray(pat1, dtype=np.int32)
    pat2 = np.asarray(pat2, dtype=np.int32)

    hamming_dist = int(np.sum(pat1 != pat2))
    accuracy = float(1.0 - (hamming_dist / len(pat1)))

    return {
        "pixel_accuracy": accuracy,
        "hamming_distance": hamming_dist,
    }
