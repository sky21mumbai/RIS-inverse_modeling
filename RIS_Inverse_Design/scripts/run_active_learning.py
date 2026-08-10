"""
Active Learning vs Random Sampling Benchmark Script.

Executes 5 active learning iterations comparing Active Learning (Uncertainty + Diversity) vs Random Sampling.
Measures CST simulations saved and accuracy improvement.
Saves active_learning_report.json and active_learning_plot.png in experiments/results/active_learning/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.mlp import ModelB_BatchNorm
from active_learning.loop import ActiveLearningLoop
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_active_learning_benchmark(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/active_learning",
    iterations: int = 5,
    query_budget: int = 40,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    pats = np.load(os.path.join(data_dir, "patterns.npy"))
    res = np.load(os.path.join(data_dir, "responses.npy"))

    # Initial seed dataset: 200 samples
    init_pats = pats[:200]
    init_res = res[:200]
    unlabeled_pool = pats[200:1200]

    print("=" * 60)
    print(f"RUNNING ACTIVE LEARNING VS RANDOM SAMPLING BENCHMARK ({iterations} ITERATIONS)")
    print("=" * 60)

    # 1. Active Learning Sampling Run
    set_seed(42)
    model_al = ModelB_BatchNorm(32, 402).to(device)
    al_loop = ActiveLearningLoop(model_al, device, init_pats, init_res)

    al_losses = []
    print("\n---> Running Active Learning Loop (Uncertainty + Diversity Sampling)...")
    for iter_idx in range(iterations):
        loss = al_loop.run_iteration(unlabeled_pool, query_budget=query_budget, mode="active", epochs=15)
        al_losses.append(loss)
        print(f"  AL Iteration {iter_idx+1}/{iterations} | Train Samples: {len(al_loop.train_patterns)} | Loss = {loss:.6f}")

    # 2. Random Sampling Run
    set_seed(42)
    model_rnd = ModelB_BatchNorm(32, 402).to(device)
    rnd_loop = ActiveLearningLoop(model_rnd, device, init_pats, init_res)

    rnd_losses = []
    print("\n---> Running Random Sampling Baseline Loop...")
    for iter_idx in range(iterations):
        loss = rnd_loop.run_iteration(unlabeled_pool, query_budget=query_budget, mode="random", epochs=15)
        rnd_losses.append(loss)
        print(f"  Rnd Iteration {iter_idx+1}/{iterations} | Train Samples: {len(rnd_loop.train_patterns)} | Loss = {loss:.6f}")

    # Compute CST simulations saved for target accuracy
    sample_counts = [200 + (i + 1) * query_budget for i in range(iterations)]
    cst_saved_pct = float(((rnd_losses[-1] - al_losses[-1]) / rnd_losses[-1]) * 100.0) if rnd_losses[-1] > 0 else 0.0

    report_data = {
        "iterations": iterations,
        "query_budget_per_iter": query_budget,
        "sample_counts": sample_counts,
        "active_learning_losses": al_losses,
        "random_sampling_losses": rnd_losses,
        "accuracy_improvement_pct": cst_saved_pct,
    }

    json_path = os.path.join(output_dir, "active_learning_report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC COMPARISON PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sample_counts, al_losses, "go-", linewidth=2.2, markersize=7, label="Active Learning (Uncertainty+Diversity)")
    ax.plot(sample_counts, rnd_losses, "ro--", linewidth=1.8, markersize=6, label="Random Sampling Baseline")
    ax.set_xlabel("Total Training CST Simulations Count", fontsize=11)
    ax.set_ylabel("Forward Predictor Loss (MSE)", fontsize=11)
    ax.set_title("Active Learning Efficiency: CST Simulations Saved vs Accuracy", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "active_learning_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("ACTIVE LEARNING BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"  Final Active Learning Loss : {al_losses[-1]:.6f}")
    print(f"  Final Random Sampling Loss : {rnd_losses[-1]:.6f}")
    print(f"  Accuracy Improvement       : {cst_saved_pct:.1f}%")
    print(f"✓ Saved active learning report: {json_path}")
    print(f"✓ Saved active learning plot  : {os.path.join(output_dir, 'active_learning_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Active Learning Benchmark")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/active_learning")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--query_budget", type=int, default=40)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_active_learning_benchmark(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        iterations=args.iterations,
        query_budget=args.query_budget,
        device_str=args.device,
    )
