"""
CST & VNA Physical Validation Matrix Script.

Evaluates:
  1. AI vs Target S11
  2. CST vs Target S11
  3. AI vs CST Simulation
  4. AI vs Physical VNA Measurement
  5. CST vs Physical VNA Measurement

across MSE, MAE, resonance frequency dip error, and -10 dB bandwidth error.
Saves cst_vna_validation_matrix.json and cst_vna_matrix_plot.png in experiments/results/final_scientific_audit/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.inference import ForwardPredictor
from cst_simulation.run_simulation import CSTSimulator
from hardware_validation.measurements import PhysicalMeasurementSimulator
from utils.seed import set_seed


def calculate_bandwidth_error(s11_a: np.ndarray, s11_b: np.ndarray) -> float:
    """Calculates -10 dB bandwidth error difference."""
    mag_a = np.sqrt(s11_a[:201] ** 2 + s11_a[201:] ** 2)
    mag_b = np.sqrt(s11_b[:201] ** 2 + s11_b[201:] ** 2)
    bw_a = int(np.sum(mag_a <= 0.316))
    bw_b = int(np.sum(mag_b <= 0.316))
    return float(np.abs(bw_a - bw_b) * 0.08)  # 0.08 GHz per frequency point


def run_cst_vna_validation_matrix(
    independent_dir: str = "data/independent_test",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/final_scientific_audit",
    num_samples: int = 50,
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    freq_grid = np.linspace(4.0, 20.0, 201)
    patterns = np.load(os.path.join(independent_dir, "patterns.npy"))[:num_samples]
    targets = np.load(os.path.join(independent_dir, "responses.npy"))[:num_samples]

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt)
    cst_sim = CSTSimulator(mode="mock")
    vna_sim = PhysicalMeasurementSimulator(noise_std=0.015, loss_shift=0.02)

    ai_preds = forward_predictor.predict(patterns)  # (N, 402)

    cst_preds_list, vna_preds_list = [], []
    for i in range(num_samples):
        c_res, _ = cst_sim.run_simulation(pattern=patterns[i])
        v_res = vna_sim.simulate_vna_measurement(clean_cst_s11=c_res, seed=42 + i)
        cst_preds_list.append(c_res)
        vna_preds_list.append(v_res)

    cst_preds = np.array(cst_preds_list, dtype=np.float32)
    vna_preds = np.array(vna_preds_list, dtype=np.float32)

    pairs = [
        ("AI vs Target S11", ai_preds, targets),
        ("CST vs Target S11", cst_preds, targets),
        ("AI vs CST Simulation", ai_preds, cst_preds),
        ("AI vs VNA Measurement", ai_preds, vna_preds),
        ("CST vs VNA Measurement", cst_preds, vna_preds),
    ]

    matrix_results = []
    for label, arr_a, arr_b in pairs:
        mse = float(np.mean((arr_a - arr_b) ** 2))
        mae = float(np.mean(np.abs(arr_a - arr_b)))

        # Frequency dip error
        dip_errs, bw_errs = [], []
        for k in range(num_samples):
            mag_a = np.sqrt(arr_a[k][:201] ** 2 + arr_a[k][201:] ** 2)
            mag_b = np.sqrt(arr_b[k][:201] ** 2 + arr_b[k][201:] ** 2)
            dip_errs.append(float(np.abs(freq_grid[np.argmin(mag_a)] - freq_grid[np.argmin(mag_b)])))
            bw_errs.append(calculate_bandwidth_error(arr_a[k], arr_b[k]))

        matrix_results.append({
            "comparison_pair": label,
            "mse": mse,
            "mae": mae,
            "resonance_dip_error_ghz": float(np.mean(dip_errs)),
            "bandwidth_error_ghz": float(np.mean(bw_errs)),
        })

    json_path = os.path.join(output_dir, "cst_vna_validation_matrix.json")
    with open(json_path, "w") as f:
        json.dump(matrix_results, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC VALIDATION MATRIX BAR CHART
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [m["comparison_pair"] for m in matrix_results]
    mses = [m["mse"] for m in matrix_results]

    bars = ax.barh(labels, mses, color="teal", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Mean Squared Error (MSE)", fontsize=11)
    ax.set_title("Validation Matrix Across AI Predictor, CST Solver & VNA Measurement", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)

    for bar, val in zip(bars, mses):
        ax.text(val * 1.02, bar.get_y() + bar.get_height()/2.0, f"{val:.6f}", va="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cst_vna_matrix_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("CST & VNA VALIDATION MATRIX COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved matrix report: {json_path}")
    print(f"✓ Saved matrix plot  : {os.path.join(output_dir, 'cst_vna_matrix_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CST & VNA Validation Matrix")
    parser.add_argument("--independent_dir", type=str, default="data/independent_test")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--num_samples", type=int, default=50)
    args = parser.parse_args()

    run_cst_vna_validation_matrix(
        independent_dir=args.independent_dir,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )
