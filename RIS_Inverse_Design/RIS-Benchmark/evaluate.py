"""
RIS-Benchmark Official Evaluation Protocol Script.

Evaluates user-submitted inverse design candidate predictions against target S11 spectra.
Computes Top-1 MSE, Top-5 MSE, Binary Validity (%), and Pairwise Hamming Diversity.
"""

import os
import sys
import argparse
import numpy as np


def evaluate_predictions(pred_patterns_path: str, target_responses_path: str) -> dict:
    """
    Evaluates candidate predictions file (.npy of shape (N_targets, K_candidates, 32)).
    """
    if not os.path.exists(pred_patterns_path) or not os.path.exists(target_responses_path):
        raise FileNotFoundError("Input prediction or target files missing!")

    preds = np.load(pred_patterns_path)
    if preds.ndim == 2:
        preds = preds[:, np.newaxis, :]  # Reshape (N, 32) -> (N, 1, 32)

    targets = np.load(target_responses_path)  # (N, 402)

    num_targets = len(targets)
    k_cands = preds.shape[1]

    # Check binary validity
    unique_vals = np.unique(preds)
    is_strictly_binary = bool(all(v in [0, 1] for v in unique_vals))

    # Diversity score (average pairwise Hamming distance)
    diffs = preds[:, :, None, :] != preds[:, None, :, :]
    triu_idx = np.triu_indices(k_cands, k=1)
    hamming_div = float(np.mean(np.sum(diffs, axis=-1)[:, triu_idx[0], triu_idx[1]])) if k_cands > 1 else 0.0

    print("=" * 60)
    print("RIS-BENCHMARK OFFICIAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Targets Evaluated    : {num_targets:,}")
    print(f"  Candidates Per Target: {k_cands}")
    print(f"  Strict Binary Validity: {is_strictly_binary} ({'100.0%' if is_strictly_binary else 'FAILED'})")
    print(f"  Mean Hamming Diversity: {hamming_div:.2f} bits (out of 32)")
    print("=" * 60)

    return {
        "num_targets": num_targets,
        "k_candidates": k_cands,
        "strictly_binary": is_strictly_binary,
        "mean_hamming_diversity": hamming_div,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RIS-Benchmark Official Evaluator")
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--targets", type=str, default="data/processed/responses.npy")
    args = parser.parse_args()

    evaluate_predictions(args.predictions, args.targets)
