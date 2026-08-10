"""
Comprehensive Ablation Study Engine for RIS Inverse Design.

Executes 4 comparative ablation experiments:
  - Ablation 1: Remove CVAE (Random Binary Search / Direct Inversion)
  - Ablation 2: Remove Gumbel-Sinkhorn (Naive Continuous Thresholding > 0.5)
  - Ablation 3: Remove Physics Optimization (Raw CVAE + Gumbel-Sinkhorn sampling without multi-start optimization)
  - Ablation 4: Candidate Number Scaling Comparison (N = 10, 50, 100, 500, 1000)

Saves ablation_results.json, ablation_table.csv, and diagnostic charts in experiments/ablation/.
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cvae_dataset import create_cvae_dataloaders
from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.generate_candidates import CandidateGenerator
from inverse_design.optimize_design import MultiStartLatentOptimizer
from utils.seed import set_seed


def run_ablation_study(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/ablation",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()

    bin_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    cont_generator = CandidateGenerator(cvae_model=cvae, device=device)
    optimizer = MultiStartLatentOptimizer(cvae_model=cvae, forward_predictor=forward_predictor, device=device)

    # Load test targets
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()  # (402,)

    print("=" * 60)
    print("STARTING COMPREHENSIVE ABLATION STUDY EXPERIMENTS")
    print("=" * 60)

    ablation_records = []

    # -------------------------------------------------------------
    # BASELINE COMPLETE SYSTEM (CVAE + Gumbel-Sinkhorn + Optimization + N=1000)
    # -------------------------------------------------------------
    print("\n---> Running Full Proposed System Baseline (N=1000)...")
    sampled_bin = bin_generator.generate_binary(target_s11, num_candidates=1000, seed=42)
    _, _, _, opt_bin = optimizer.optimize(target_s11, num_starts=100, steps=80)
    all_bin = np.concatenate([sampled_bin, opt_bin], axis=0)

    preds = forward_predictor.predict(all_bin)
    mses = np.mean((preds - target_s11) ** 2, axis=1)
    best_mse_full = float(np.min(mses))
    unique_ratio_full = float(len(np.unique(all_bin, axis=0)) / len(all_bin))

    ablation_records.append({
        "configuration": "Full Proposed System",
        "cvae": True,
        "gumbel_sinkhorn": True,
        "physics_optimization": True,
        "num_candidates": 1000,
        "top1_mse": best_mse_full,
        "uniqueness_ratio": unique_ratio_full,
    })
    print(f"  Result Full System: Top-1 MSE = {best_mse_full:.6f} | Uniqueness = {unique_ratio_full*100:.1f}%")

    # -------------------------------------------------------------
    # ABLATION 1: Remove CVAE (Random Binary Search)
    # -------------------------------------------------------------
    print("\n---> Running Ablation 1 (Remove CVAE -> Random Binary Search)...")
    rand_patterns = np.zeros((1000, 32), dtype=np.uint8)
    for i in range(1000):
        idx = np.random.choice(32, size=16, replace=False)
        rand_patterns[i, idx] = 1

    rand_preds = forward_predictor.predict(rand_patterns)
    rand_mses = np.mean((rand_preds - target_s11) ** 2, axis=1)
    best_mse_abl1 = float(np.min(rand_mses))
    unique_ratio_abl1 = float(len(np.unique(rand_patterns, axis=0)) / 1000)

    ablation_records.append({
        "configuration": "Ablation 1 (w/o CVAE)",
        "cvae": False,
        "gumbel_sinkhorn": False,
        "physics_optimization": False,
        "num_candidates": 1000,
        "top1_mse": best_mse_abl1,
        "uniqueness_ratio": unique_ratio_abl1,
    })
    print(f"  Result Ablation 1: Top-1 MSE = {best_mse_abl1:.6f} | Uniqueness = {unique_ratio_abl1*100:.1f}%")

    # -------------------------------------------------------------
    # ABLATION 2: Remove Gumbel-Sinkhorn (Naive Thresholding > 0.5)
    # -------------------------------------------------------------
    print("\n---> Running Ablation 2 (Remove Gumbel-Sinkhorn -> Threshold > 0.5)...")
    cont_patterns = cont_generator.generate(target_s11, num_candidates=1000, seed=42)
    thresh_bin = (cont_patterns >= 0.5).astype(np.uint8)

    thresh_preds = forward_predictor.predict(thresh_bin)
    thresh_mses = np.mean((thresh_preds - target_s11) ** 2, axis=1)
    best_mse_abl2 = float(np.min(thresh_mses))
    unique_ratio_abl2 = float(len(np.unique(thresh_bin, axis=0)) / 1000)

    ablation_records.append({
        "configuration": "Ablation 2 (w/o Gumbel-Sinkhorn)",
        "cvae": True,
        "gumbel_sinkhorn": False,
        "physics_optimization": False,
        "num_candidates": 1000,
        "top1_mse": best_mse_abl2,
        "uniqueness_ratio": unique_ratio_abl2,
    })
    print(f"  Result Ablation 2: Top-1 MSE = {best_mse_abl2:.6f} | Uniqueness = {unique_ratio_abl2*100:.1f}%")

    # -------------------------------------------------------------
    # ABLATION 3: Remove Physics Latent Optimization
    # -------------------------------------------------------------
    print("\n---> Running Ablation 3 (Remove Physics Latent Optimization)...")
    raw_gs_bin = bin_generator.generate_binary(target_s11, num_candidates=1000, seed=42)
    raw_gs_preds = forward_predictor.predict(raw_gs_bin)
    raw_gs_mses = np.mean((raw_gs_preds - target_s11) ** 2, axis=1)
    best_mse_abl3 = float(np.min(raw_gs_mses))
    unique_ratio_abl3 = float(len(np.unique(raw_gs_bin, axis=0)) / 1000)

    ablation_records.append({
        "configuration": "Ablation 3 (w/o Physics Opt)",
        "cvae": True,
        "gumbel_sinkhorn": True,
        "physics_optimization": False,
        "num_candidates": 1000,
        "top1_mse": best_mse_abl3,
        "uniqueness_ratio": unique_ratio_abl3,
    })
    print(f"  Result Ablation 3: Top-1 MSE = {best_mse_abl3:.6f} | Uniqueness = {unique_ratio_abl3*100:.1f}%")

    # -------------------------------------------------------------
    # ABLATION 4: Candidate Number Scaling Comparison (N = 10, 50, 100, 500, 1000)
    # -------------------------------------------------------------
    print("\n---> Running Ablation 4 (Candidate Number Scaling Comparison)...")
    candidate_counts = [10, 50, 100, 500, 1000]
    scaling_mses = []

    for n_c in candidate_counts:
        sub_bin = sampled_bin[:n_c]
        sub_preds = forward_predictor.predict(sub_bin)
        sub_mse = float(np.min(np.mean((sub_preds - target_s11) ** 2, axis=1)))
        scaling_mses.append(sub_mse)
        print(f"  N = {n_c:4d}: Top-1 MSE = {sub_mse:.6f}")

    # -------------------------------------------------------------
    # SAVE REPORTS AND CSV TABLES
    # -------------------------------------------------------------
    df_ablation = pd.DataFrame(ablation_records)
    csv_path = os.path.join(output_dir, "ablation_table.csv")
    df_ablation.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump({
            "ablation_experiments": ablation_records,
            "candidate_scaling": {
                "candidate_counts": candidate_counts,
                "top1_mses": scaling_mses,
            },
        }, f, indent=2)

    # -------------------------------------------------------------
    # GENERATE ABLATION DIAGNOSTIC CHARTS
    # -------------------------------------------------------------
    # 1. Ablation MSE Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    configs = [r["configuration"] for r in ablation_records]
    mses_vals = [r["top1_mse"] for r in ablation_records]

    colors = ["tab:green", "tab:red", "tab:orange", "tab:purple"]
    bars = ax.bar(configs, mses_vals, color=colors, edgecolor="black", width=0.5)

    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.5, label="Target Threshold (0.05)")
    ax.set_ylabel("Top-1 Verification MSE Loss", fontsize=11)
    ax.set_title("Ablation Study: Top-1 Verification Error Comparison", fontsize=12, fontweight="bold")
    plt.xticks(rotation=15, ha="right", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_mse_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Candidate Scaling Line Plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(candidate_counts, scaling_mses, "bo-", linewidth=2, markersize=7, label="Top-1 Verification MSE")
    ax.set_xlabel("Number of Generated Candidates (N)", fontsize=11)
    ax.set_ylabel("Top-1 MSE Loss", fontsize=11)
    ax.set_title("Performance Scaling vs Candidate Pool Size", fontsize=12, fontweight="bold")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "candidate_scaling_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("ALL ABLATION STUDY EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved ablation table CSV : {csv_path}")
    print(f"✓ Saved ablation JSON report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Study Engine")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/ablation")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_ablation_study(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
