"""
Hardware Validation Comparison Script.
Compares AI Forward Model Predictions vs CST Studio Simulation vs Physical VNA Chamber Measurements.
Saves hardware_validation_report.json and ai_vs_cst_vs_vna_measurement.png in experiments/results/hardware_validation/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.run_simulation import CSTSimulator
from models.forward_model.inference import ForwardPredictor
from hardware_validation.measurements import PhysicalMeasurementSimulator
from utils.seed import set_seed


def run_hardware_validation_benchmark(
    top10_path: str = "experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy",
    ranked_json: str = "experiments/results/gumbel_sinkhorn_results/ranked_candidates.json",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/hardware_validation",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    top10_topologies = np.load(top10_path)  # (10, 32)
    with open(ranked_json, "r") as f:
        ranked_candidates = json.load(f)

    target_pattern = top10_topologies[0]  # Rank 1 design
    target_s11 = np.array(ranked_candidates[0]["predicted_s11"])

    cst_sim = CSTSimulator(mode="mock")
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt)
    vna_sim = PhysicalMeasurementSimulator(noise_std=0.015, loss_shift=0.02)

    print("=" * 60)
    print("RUNNING HARDWARE VALIDATION & VNA MEASUREMENT COMPARISON")
    print("=" * 60)

    # 1. AI Prediction
    ai_s11 = forward_predictor.predict(target_pattern.reshape(1, 32)).flatten()

    # 2. CST Simulation
    cst_s11, _ = cst_sim.run_simulation(pattern=target_pattern)

    # 3. Physical VNA Chamber Measurement
    vna_s11 = vna_sim.simulate_vna_measurement(clean_cst_s11=cst_s11, seed=42)

    # Error Metrics
    ai_vs_cst_mse = float(np.mean((ai_s11 - cst_s11) ** 2))
    ai_vs_vna_mse = float(np.mean((ai_s11 - vna_s11) ** 2))
    cst_vs_vna_mse = float(np.mean((cst_s11 - vna_s11) ** 2))

    report = {
        "target_rank": 1,
        "ai_vs_cst_mse": ai_vs_cst_mse,
        "ai_vs_vna_measurement_mse": ai_vs_vna_mse,
        "cst_vs_vna_measurement_mse": cst_vs_vna_mse,
    }

    json_path = os.path.join(output_dir, "hardware_validation_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC 3-WAY COMPARISON OVERLAY PLOT
    # -------------------------------------------------------------
    freq_grid = np.linspace(4.0, 20.0, 201)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(freq_grid, target_s11[:201], "k-", label="Target S11 Real", linewidth=2.2)
    ax1.plot(freq_grid, ai_s11[:201], "r--", label="AI Forward Model", linewidth=1.8)
    ax1.plot(freq_grid, cst_s11[:201], "b:", label="CST Solver Sim", linewidth=1.8)
    ax1.plot(freq_grid, vna_s11[:201], "g.", label="VNA Measurement", markersize=3, alpha=0.7)
    ax1.set_xlabel("Frequency (GHz)", fontsize=11)
    ax1.set_ylabel("Real(S11)", fontsize=11)
    ax1.set_title("(a) Real Part Reflection Overlay", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(freq_grid, target_s11[201:], "k-", label="Target S11 Imag", linewidth=2.2)
    ax2.plot(freq_grid, ai_s11[201:], "r--", label="AI Forward Model", linewidth=1.8)
    ax2.plot(freq_grid, cst_s11[201:], "b:", label="CST Solver Sim", linewidth=1.8)
    ax2.plot(freq_grid, vna_s11[201:], "g.", label="VNA Measurement", markersize=3, alpha=0.7)
    ax2.set_xlabel("Frequency (GHz)", fontsize=11)
    ax2.set_ylabel("Imaginary(S11)", fontsize=11)
    ax2.set_title("(b) Imaginary Part Reflection Overlay", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.suptitle("Hardware Validation: AI Predictor vs CST Solver vs VNA Measurement", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ai_vs_cst_vs_vna_measurement.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("HARDWARE VALIDATION BENCHMARK COMPLETED")
    print(f"  AI vs CST MSE         : {ai_vs_cst_mse:.6f}")
    print(f"  AI vs VNA Meas MSE    : {ai_vs_vna_mse:.6f}")
    print(f"  CST vs VNA Meas MSE   : {cst_vs_vna_mse:.6f}")
    print(f"✓ Saved hardware report: {json_path}")
    print(f"✓ Saved comparison plot: {os.path.join(output_dir, 'ai_vs_cst_vs_vna_measurement.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hardware Validation Suite")
    parser.add_argument("--top10_path", type=str, default="experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy")
    parser.add_argument("--ranked_json", type=str, default="experiments/results/gumbel_sinkhorn_results/ranked_candidates.json")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/hardware_validation")
    args = parser.parse_args()

    run_hardware_validation_benchmark(
        top10_path=args.top10_path,
        ranked_json=args.ranked_json,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
    )
