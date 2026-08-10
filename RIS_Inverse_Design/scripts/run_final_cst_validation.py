"""
CST Studio Suite Simulation Validation Script for Inverse Designed RIS Topologies.
Runs CST simulation (mock physical analytical model or full CST Studio automation) on top-ranked
binary candidate topologies, extracts simulated S11, and compares CST Simulated S11 vs Target S11 vs Forward MLP S11.
Saves outputs in experiments/results/cst_validation/.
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
from utils.metrics import compute_s11_metrics


def run_cst_validation(
    top10_path: str = "experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy",
    ranked_json: str = "experiments/results/gumbel_sinkhorn_results/ranked_candidates.json",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/cst_validation",
    mode: str = "mock",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(top10_path) or not os.path.exists(ranked_json):
        print(f"Top 10 binary designs not found at {top10_path}. Running generate_final_design.py first...")
        os.system(f"{sys.executable} scripts/generate_final_design.py --num_candidates 1000 --top_k 10")

    top10_topologies = np.load(top10_path)  # (10, 32)
    with open(ranked_json, "r") as f:
        ranked_candidates = json.load(f)

    # 1. Instantiate CST Simulator and Forward Predictor
    cst_sim = CSTSimulator(mode=mode)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt)

    print("=" * 60)
    print(f"RUNNING CST ELECTROMAGNETIC SIMULATION VALIDATION ({len(top10_topologies)} DESIGNS, MODE={mode.upper()})")
    print("=" * 60)

    freq_grid = np.linspace(4.0, 20.0, 201)
    validation_results = []

    for i in range(min(5, len(top10_topologies))):
        binary_pattern = top10_topologies[i]  # (32,)
        target_s11 = np.array(ranked_candidates[i]["predicted_s11"])  # (402,)

        # Run CST Electromagnetic Simulation
        sim_s11, sim_info = cst_sim.run_simulation(pattern=binary_pattern)  # (402,)

        # Run Forward MLP Prediction
        mlp_s11 = forward_predictor.predict(binary_pattern.reshape(1, 32)).flatten()  # (402,)

        # Metrics comparison
        cst_vs_target_metrics = compute_s11_metrics(sim_s11.reshape(1, 402), target_s11.reshape(1, 402))
        cst_vs_mlp_metrics = compute_s11_metrics(sim_s11.reshape(1, 402), mlp_s11.reshape(1, 402))

        validation_results.append({
            "rank": i + 1,
            "binary_pattern": binary_pattern.tolist(),
            "cst_vs_target_mse": cst_vs_target_metrics["mse"],
            "cst_vs_mlp_mse": cst_vs_mlp_metrics["mse"],
            "cst_simulated_s11": sim_s11.tolist(),
            "mlp_predicted_s11": mlp_s11.tolist(),
            "target_s11": target_s11.tolist(),
        })

        print(f"  Design Rank {i+1}: CST vs Target MSE = {cst_vs_target_metrics['mse']:.6f} | CST vs MLP MSE = {cst_vs_mlp_metrics['mse']:.6f}")

    # Save JSON report
    report_path = os.path.join(output_dir, "cst_validation_report.json")
    with open(report_path, "w") as f:
        json.dump(validation_results, f, indent=2)
    print(f"\n✓ Saved CST validation report to {report_path}")

    # -------------------------------------------------------------
    # GENERATE CST OVERLAY COMPARISON FIGURE
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    rank1_data = validation_results[0]
    cst_s11_1 = np.array(rank1_data["cst_simulated_s11"])
    mlp_s11_1 = np.array(rank1_data["mlp_predicted_s11"])
    tgt_s11_1 = np.array(rank1_data["target_s11"])

    # Real part overlay
    ax1.plot(freq_grid, tgt_s11_1[:201], "k-", label="Target Real S11", linewidth=2.5)
    ax1.plot(freq_grid, mlp_s11_1[:201], "r--", label="Forward MLP Pred Real", linewidth=2)
    ax1.plot(freq_grid, cst_s11_1[:201], "b:", label="CST Sim Real", linewidth=2)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Real(S11)")
    ax1.set_title("Real Part S11 Spectrum Validation")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Imaginary part overlay
    ax2.plot(freq_grid, tgt_s11_1[201:], "k-", label="Target Imag S11", linewidth=2.5)
    ax2.plot(freq_grid, mlp_s11_1[201:], "r--", label="Forward MLP Pred Imag", linewidth=2)
    ax2.plot(freq_grid, cst_s11_1[201:], "b:", label="CST Sim Imag", linewidth=2)
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Imaginary(S11)")
    ax2.set_title("Imaginary Part S11 Spectrum Validation")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(f"CST Simulation vs Forward MLP Prediction vs Target S11 Spectrum (Rank 1 Design)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "cst_vs_target_vs_mlp_s11.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved CST comparison plot to {plot_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CST Validation for Inverse Designed RIS Topologies")
    parser.add_argument("--top10_path", type=str, default="experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy")
    parser.add_argument("--ranked_json", type=str, default="experiments/results/gumbel_sinkhorn_results/ranked_candidates.json")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/cst_validation")
    parser.add_argument("--mode", type=str, default="mock", help="'mock' or 'cst'")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_cst_validation(
        top10_path=args.top10_path,
        ranked_json=args.ranked_json,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
        mode=args.mode,
        device_str=args.device,
    )
