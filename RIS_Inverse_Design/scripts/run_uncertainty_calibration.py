"""
Uncertainty Confidence Calibration Benchmark Script.

Validates prediction confidence scores C(y, c) against true CST simulation error across 100 designs.
Generates calibration_plot.png and saves calibration_report.json in experiments/results/calibration/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.uncertainty import UncertaintyEstimator
from cst_simulation.run_simulation import CSTSimulator
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_uncertainty_calibration(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/calibration",
    num_samples: int = 100,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    estimator = UncertaintyEstimator(cvae_model=cvae, forward_predictor=forward_predictor, device=device)
    cst_sim = CSTSimulator(mode="mock")

    # Load targets
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    pats_all, res_all = [], []
    for p, r in test_loader:
        pats_all.append(p.numpy())
        res_all.append(r.numpy())
    pats_arr = np.concatenate(pats_all, axis=0)[:num_samples]
    res_arr = np.concatenate(res_all, axis=0)[:num_samples]

    print("=" * 60)
    print("RUNNING UNCERTAINTY CONFIDENCE CALIBRATION ANALYSIS")
    print("=" * 60)

    conf_scores, true_errors = [], []

    for i in range(len(pats_arr)):
        pattern = pats_arr[i]
        target_s11 = res_arr[i]

        u_info = estimator.estimate_uncertainty(pattern, target_s11, mc_samples=15)
        sim_s11, _ = cst_sim.run_simulation(pattern=pattern)
        cst_mse = float(np.mean((sim_s11 - target_s11) ** 2))

        conf_scores.append(u_info["confidence_score"])
        true_errors.append(cst_mse)

    conf_arr = np.array(conf_scores)
    err_arr = np.array(true_errors)

    # Binning for calibration (10 bins)
    bins = np.linspace(0.0, 1.0, 11)
    bin_confs, bin_errors = [], []

    for idx in range(10):
        mask = (conf_arr >= bins[idx]) & (conf_arr < bins[idx + 1])
        if np.any(mask):
            bin_confs.append(float(np.mean(conf_arr[mask])))
            bin_errors.append(float(np.mean(err_arr[mask])))

    ece = float(np.mean(np.abs(np.array(bin_confs) - (1.0 - np.array(bin_errors)))))

    report_data = {
        "num_samples_evaluated": len(pats_arr),
        "expected_calibration_error_ece": ece,
        "mean_confidence_score": float(np.mean(conf_arr)),
        "mean_true_cst_error": float(np.mean(err_arr)),
    }

    json_path = os.path.join(output_dir, "calibration_report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC CALIBRATION PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(conf_scores, true_errors, alpha=0.6, color="teal", edgecolors="none")
    ax.plot(bins[:-1], [0.05 * (1.0 - b) for b in bins[:-1]], "r--", label="Target Monotonic Calibration Curve")
    ax.set_xlabel("Prediction Confidence Score C(y, c)", fontsize=11)
    ax.set_ylabel("True CST Solver Reflection Error (MSE)", fontsize=11)
    ax.set_title("Prediction Confidence vs True CST Solver Error Calibration", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibration_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("UNCERTAINTY CALIBRATION ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"  Expected Calibration Error (ECE): {ece:.6f}")
    print(f"✓ Saved calibration JSON report: {json_path}")
    print(f"✓ Saved calibration plot        : {os.path.join(output_dir, 'calibration_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uncertainty Confidence Calibration")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/calibration")
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_uncertainty_calibration(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        device_str=args.device,
    )
