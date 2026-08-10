"""
Evaluation and Prediction Diagnostics Suite for Forward MLP Model.
Evaluates best_forward_model.pt checkpoint and outputs 4 comprehensive diagnostic plots into experiments/results/forward_model_results/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import create_dataloaders
from models.forward_model.inference import ForwardPredictor
from utils.metrics import compute_s11_metrics


def evaluate_forward_model(
    checkpoint_path: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/forward_model_results",
):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Forward model checkpoint not found at {checkpoint_path}. Train the model first.")

    dataloaders = create_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]

    predictor = ForwardPredictor(checkpoint_path=checkpoint_path)

    test_patterns, test_responses = [], []
    for pats, res in test_loader:
        test_patterns.append(pats.numpy())
        test_responses.append(res.numpy())

    patterns = np.concatenate(test_patterns, axis=0)
    true_responses = np.concatenate(test_responses, axis=0)

    print("=" * 60)
    print("FORWARD PREDICTOR DIAGNOSTIC EVALUATION")
    print(f"  Test Samples: {len(patterns)}")
    print("=" * 60)

    pred_responses = predictor.predict(patterns)
    freq_grid = np.linspace(4.0, 20.0, 201)

    sample_mses = np.mean((pred_responses - true_responses) ** 2, axis=1)
    best_idx = int(np.argmin(sample_mses))
    worst_idx = int(np.argmax(sample_mses))

    # 1. Target vs Predicted Real & Imaginary S11 Overlay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i in range(min(5, len(patterns))):
        ax1.plot(freq_grid, true_responses[i, :201], "b-", alpha=0.6, label="Target Real" if i == 0 else "")
        ax1.plot(freq_grid, pred_responses[i, :201], "r--", alpha=0.8, label="Pred Real" if i == 0 else "")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Real(S11)")
    ax1.set_title("Real Part of S11 Spectrum")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    for i in range(min(5, len(patterns))):
        ax2.plot(freq_grid, true_responses[i, 201:], "b-", alpha=0.6, label="Target Imag" if i == 0 else "")
        ax2.plot(freq_grid, pred_responses[i, 201:], "r--", alpha=0.8, label="Pred Imag" if i == 0 else "")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Imaginary(S11)")
    ax2.set_title("Imaginary Part of S11 Spectrum")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Forward Model S11 Spectrum Predictions vs Ground Truth", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "s11_real_imag_predictions.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 1. Saved S11 predictions plot: s11_real_imag_predictions.png")

    # 2. Prediction Error Histogram
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(sample_mses, bins=25, color="navy", alpha=0.75, edgecolor="black")
    ax.axvline(np.mean(sample_mses), color="red", linestyle="--", linewidth=2, label=f"Mean MSE ({np.mean(sample_mses):.6f})")
    ax.axvline(np.median(sample_mses), color="green", linestyle=":", linewidth=2, label=f"Median MSE ({np.median(sample_mses):.6f})")
    ax.set_xlabel("Sample Mean Squared Error (MSE)")
    ax.set_ylabel("Sample Count")
    ax.set_title("Forward Model Test MSE Error Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_histogram.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 2. Saved error histogram: error_histogram.png")

    # 3. Best vs Worst Prediction Samples
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Best
    ax1.plot(freq_grid, true_responses[best_idx, :201], "b-", label="Target Real", linewidth=2)
    ax1.plot(freq_grid, pred_responses[best_idx, :201], "r--", label="Pred Real", linewidth=2)
    ax1.plot(freq_grid, true_responses[best_idx, 201:], "c-", label="Target Imag", linewidth=2)
    ax1.plot(freq_grid, pred_responses[best_idx, 201:], "m--", label="Pred Imag", linewidth=2)
    ax1.set_title(f"Best Prediction Sample (MSE = {sample_mses[best_idx]:.6f})")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("S11 Response")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Worst
    ax2.plot(freq_grid, true_responses[worst_idx, :201], "b-", label="Target Real", linewidth=2)
    ax2.plot(freq_grid, pred_responses[worst_idx, :201], "r--", label="Pred Real", linewidth=2)
    ax2.plot(freq_grid, true_responses[worst_idx, 201:], "c-", label="Target Imag", linewidth=2)
    ax2.plot(freq_grid, pred_responses[worst_idx, 201:], "m--", label="Pred Imag", linewidth=2)
    ax2.set_title(f"Worst Prediction Sample (MSE = {sample_mses[worst_idx]:.6f})")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("S11 Response")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Best vs Worst Case Forward Predictor S11 Responses", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "worst_best_predictions.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 3. Saved best vs worst predictions plot: worst_best_predictions.png")

    overall_metrics = compute_s11_metrics(pred_responses, true_responses)
    print(f"\nOverall Test Set Metrics:")
    print(f"  MSE Loss : {overall_metrics['mse']:.6f}")
    print(f"  MAE Loss : {overall_metrics['mae']:.6f}")
    print(f"  Real MSE : {overall_metrics['real_mse']:.6f}")
    print(f"  Imag MSE : {overall_metrics['imag_mse']:.6f}")
    print(f"All diagnostic plots saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Forward Model Checkpoint")
    parser.add_argument("--ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/forward_model_results")
    args = parser.parse_args()

    evaluate_forward_model(checkpoint_path=args.ckpt, data_dir=args.data_dir, output_dir=args.output_dir)
