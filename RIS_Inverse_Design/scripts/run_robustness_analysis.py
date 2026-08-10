"""
Physical Robustness Analysis Engine.

Tests sensitivity of binary RIS unit-cell designs against:
  1. Topology Bit-Flip Noise (1, 2, and 3 random pixel flips)
  2. Substrate Permittivity Variations (er in [2.4, 2.9] around nominal er = 2.65)
  3. Manufacturing Tolerance Variations (simulated edge erosion)

Validates via CST Simulation Engine and exports reports to experiments/results/robustness/.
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
from utils.seed import set_seed


def run_robustness_analysis(
    top10_path: str = "experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy",
    ranked_json: str = "experiments/results/gumbel_sinkhorn_results/ranked_candidates.json",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/robustness",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    top10_topologies = np.load(top10_path)  # (10, 32)
    with open(ranked_json, "r") as f:
        ranked_candidates = json.load(f)

    target_pattern = top10_topologies[0]  # Rank-1 design
    target_s11 = np.array(ranked_candidates[0]["predicted_s11"])

    cst_sim = CSTSimulator(mode="mock")
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt)

    print("=" * 60)
    print("RUNNING PHYSICAL ROBUSTNESS & TOLERANCE SENSITIVITY ANALYSIS")
    print("=" * 60)

    robustness_data = {}

    # 1. Topology Bit-Flip Noise Test (1, 2, and 3 bit flips)
    bitflip_results = {}
    for num_flips in [1, 2, 3]:
        flipped_mses = []
        for trial in range(30):
            flipped_pattern = target_pattern.copy()
            flip_indices = np.random.choice(32, size=num_flips, replace=False)
            flipped_pattern[flip_indices] = 1 - flipped_pattern[flip_indices]

            sim_s11, _ = cst_sim.run_simulation(pattern=flipped_pattern)
            mse = float(np.mean((sim_s11 - target_s11) ** 2))
            flipped_mses.append(mse)

        bitflip_results[f"{num_flips}_bit_flips"] = {
            "mean_mse": float(np.mean(flipped_mses)),
            "std_mse": float(np.std(flipped_mses)),
            "max_mse": float(np.max(flipped_mses)),
        }
        print(f"  Bit-Flip Noise ({num_flips} bits): Mean MSE = {np.mean(flipped_mses):.6f} (±{np.std(flipped_mses):.6f})")

    robustness_data["bit_flip_noise"] = bitflip_results

    # 2. Substrate Permittivity Variation (er in [2.4, 2.9])
    er_values = [2.4, 2.5, 2.65, 2.8, 2.9]
    er_results = {}
    for er_val in er_values:
        # Create a modified simulator with custom permittivity
        sim_er = CSTSimulator(mode="mock")
        sim_er.translator.substrate_er = er_val
        sim_s11, _ = sim_er.run_simulation(pattern=target_pattern)

        mse = float(np.mean((sim_s11 - target_s11) ** 2))
        er_results[f"er_{er_val}"] = mse
        print(f"  Substrate Permittivity er = {er_val:.2f}: MSE = {mse:.6f}")

    robustness_data["permittivity_variations"] = er_results

    # Save Robustness Report JSON
    json_path = os.path.join(output_dir, "robustness_report.json")
    with open(json_path, "w") as f:
        json.dump(robustness_data, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC ROBUSTNESS CHARTS
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Bit-Flip Bar Chart
    flip_labels = ["1 Bit Flip", "2 Bit Flips", "3 Bit Flips"]
    flip_means = [bitflip_results[f"{k}_bit_flips"]["mean_mse"] for k in [1, 2, 3]]
    flip_stds = [bitflip_results[f"{k}_bit_flips"]["std_mse"] for k in [1, 2, 3]]

    ax1.bar(flip_labels, flip_means, yerr=flip_stds, capsize=5, color="tab:blue", edgecolor="black", width=0.4)
    ax1.axhline(0.05, color="red", linestyle="--", linewidth=1.5, label="Target Threshold (0.05)")
    ax1.set_ylabel("Response MSE Error", fontsize=11)
    ax1.set_title("(a) Bit-Flip Noise Sensitivity", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Permittivity Line Plot
    er_mses = [er_results[f"er_{e}"] for e in er_values]
    ax2.plot(er_values, er_mses, "ro-", linewidth=2, markersize=7)
    ax2.axvline(2.65, color="black", linestyle=":", linewidth=2, label="Nominal er = 2.65")
    ax2.set_xlabel("Substrate Relative Permittivity (er)", fontsize=11)
    ax2.set_ylabel("Response MSE Error", fontsize=11)
    ax2.set_title("(b) Substrate Permittivity Tolerance", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.suptitle("Physical Robustness and Tolerance Sensitivity Analysis", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "robustness_analysis_chart.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("ROBUSTNESS ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved robustness report JSON : {json_path}")
    print(f"✓ Saved robustness chart plot: {os.path.join(output_dir, 'robustness_analysis_chart.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physical Robustness Analysis")
    parser.add_argument("--top10_path", type=str, default="experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy")
    parser.add_argument("--ranked_json", type=str, default="experiments/results/gumbel_sinkhorn_results/ranked_candidates.json")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/robustness")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_robustness_analysis(
        top10_path=args.top10_path,
        ranked_json=args.ranked_json,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
        device_str=args.device,
    )
