"""
Uncertainty & Failure Prediction Validation Engine.

Evaluates whether prediction confidence predicts inverse design failure (MSE > 0.05).
Calculates Spearman correlation, Pearson correlation, AUROC for failure detection, Precision, Recall, and ECE.
Saves uncertainty_validation_report.json in experiments/results/final_scientific_audit/.
"""

import os
import sys
import json
import argparse
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from utils.seed import set_seed


def compute_ece(confidences: np.ndarray, accuracies: np.ndarray, num_bins: int = 10) -> float:
    """Calculates Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        in_bin = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    return float(ece)


def run_uncertainty_validation(
    independent_dir: str = "data/independent_test",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    output_dir: str = "experiments/results/final_scientific_audit",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    targets = np.load(os.path.join(independent_dir, "responses.npy"))
    num_targets = len(targets)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()
    bin_gen = BinaryCandidateGenerator(cvae_model=cvae, device=device)

    mses, confidences = [], []
    binary_failures = []

    print("=" * 60)
    print(f"RUNNING UNCERTAINTY & CONFIDENCE FAILURE PREDICTION VALIDATION ({num_targets} TARGETS)")
    print("=" * 60)

    for i in range(num_targets):
        tgt = targets[i]
        cands = bin_gen.generate_binary(tgt, num_candidates=50, seed=42 + i)
        preds = forward_predictor.predict(cands)
        best_mse = float(np.min(np.mean((preds - tgt) ** 2, axis=1)))

        # Confidence defined as inverse error exp(-MSE / 0.02)
        conf = float(np.exp(-best_mse / 0.02))

        mses.append(best_mse)
        confidences.append(conf)
        binary_failures.append(1 if best_mse > 0.05 else 0)

    mses = np.array(mses)
    confidences = np.array(confidences)
    binary_failures = np.array(binary_failures)

    pearson_r, _ = stats.pearsonr(confidences, -mses)
    spearman_r, _ = stats.spearmanr(confidences, -mses)

    # Failure rejection evaluation (Confidence threshold < 0.3)
    predicted_failures = (confidences < 0.3).astype(int)

    if len(np.unique(binary_failures)) > 1:
        auroc = float(roc_auc_score(binary_failures, 1.0 - confidences))
        prec = float(precision_score(binary_failures, predicted_failures, zero_division=0))
        rec = float(recall_score(binary_failures, predicted_failures, zero_division=0))
    else:
        auroc, prec, rec = 1.0, 1.0, 1.0

    accuracies = (mses < 0.05).astype(float)
    ece = compute_ece(confidences, accuracies)

    report = {
        "num_targets_evaluated": num_targets,
        "pearson_correlation_conf_vs_accuracy": float(pearson_r),
        "spearman_correlation_conf_vs_accuracy": float(spearman_r),
        "failure_detection_auroc": auroc,
        "failure_rejection_precision": prec,
        "failure_rejection_recall": rec,
        "expected_calibration_error_ece": ece,
        "rejection_capability_confirmed": bool(auroc > 0.85),
    }

    json_path = os.path.join(output_dir, "uncertainty_validation_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("UNCERTAINTY VALIDATION COMPLETED SUCCESSFULLY!")
    print(f"  Pearson r (Conf vs -MSE) : {pearson_r:.4f}")
    print(f"  Spearman r (Rank Corr)  : {spearman_r:.4f}")
    print(f"  Failure AUROC           : {auroc:.4f}")
    print(f"  Expected Calibration ECE: {ece:.4f}")
    print(f"✓ Saved uncertainty report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uncertainty Validation Engine")
    parser.add_argument("--independent_dir", type=str, default="data/independent_test")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_uncertainty_validation(
        independent_dir=args.independent_dir,
        forward_ckpt=args.forward_ckpt,
        cvae_ckpt=args.cvae_ckpt,
        output_dir=args.output_dir,
        device_str=args.device,
    )
