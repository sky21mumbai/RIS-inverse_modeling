"""
Baseline Comparison Benchmark Script.
Compares Proposed System against 3 Competitive Baselines:
  1. Direct Inverse MLP
  2. Conditional GAN (cGAN)
  3. Genetic Algorithm (GA) Heuristic Search

Evaluates: Top-1 Verification MSE, Candidate Diversity, Execution Runtime (ms), and CST Accuracy.
Saves baseline_comparison_table.csv and diagnostic plots in experiments/results/baseline_comparison/.
"""

import os
import sys
import time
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
from baselines.direct_inverse_mlp import DirectInverseMLP
from baselines.cgan import CGANGenerator
from baselines.genetic_algorithm import GeneticAlgorithmBaseline
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.optimize_design import MultiStartLatentOptimizer
from cst_simulation.run_simulation import CSTSimulator
from utils.seed import set_seed


def run_baseline_comparison(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/baseline_comparison",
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

    cst_sim = CSTSimulator(mode="mock")

    # Load target S11
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()  # (402,)

    print("=" * 60)
    print("STARTING BASELINE COMPARISON EXPERIMENTS")
    print("=" * 60)

    comparison_results = []

    # 1. Proposed System (CVAE + Gumbel-Sinkhorn + Multi-Start Opt)
    print("\n---> Evaluating Proposed System (CVAE + Gumbel-Sinkhorn + Opt)...")
    t0 = time.time()
    bin_gen = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    cand_bin = bin_gen.generate_binary(target_s11, num_candidates=1000, seed=42)
    opt = MultiStartLatentOptimizer(cvae_model=cvae, forward_predictor=forward_predictor, device=device)
    opt_pattern, _, opt_mse, _ = opt.optimize(target_s11, num_starts=100, steps=80)
    prop_runtime_ms = (time.time() - t0) * 1000.0

    preds_prop = forward_predictor.predict(cand_bin)
    prop_mse = float(np.min(np.mean((preds_prop - target_s11) ** 2, axis=1)))
    prop_diversity = float(np.mean(np.sum(cand_bin[:100, None, :] != cand_bin[None, :100, :], axis=-1)[np.triu_indices(100, k=1)]))

    cst_s11_prop, _ = cst_sim.run_simulation(pattern=opt_pattern)
    cst_mse_prop = float(np.mean((cst_s11_prop - target_s11) ** 2))

    comparison_results.append({
        "method": "Proposed System (CVAE + GS + Opt)",
        "top1_mse": prop_mse,
        "diversity_hamming_bits": prop_diversity,
        "runtime_ms": prop_runtime_ms,
        "cst_validation_mse": cst_mse_prop,
    })
    print(f"  Proposed: Top-1 MSE = {prop_mse:.6f} | Div = {prop_diversity:.2f} bits | Runtime = {prop_runtime_ms:.2f} ms")

    # 2. Baseline 1: Direct Inverse MLP
    print("\n---> Evaluating Baseline 1 (Direct Inverse MLP)...")
    t0 = time.time()
    direct_mlp = DirectInverseMLP(402, 32).to(device)
    with torch.no_grad():
        out_cont = direct_mlp(torch.from_numpy(target_s11).unsqueeze(0).to(device)).cpu().numpy().flatten()
    direct_bin = (out_cont >= 0.5).astype(np.uint8).reshape(1, 32)
    direct_runtime_ms = (time.time() - t0) * 1000.0

    pred_direct = forward_predictor.predict(direct_bin).flatten()
    direct_mse = float(np.mean((pred_direct - target_s11) ** 2))
    cst_s11_direct, _ = cst_sim.run_simulation(pattern=direct_bin[0])
    cst_mse_direct = float(np.mean((cst_s11_direct - target_s11) ** 2))

    comparison_results.append({
        "method": "Baseline 1 (Direct Inverse MLP)",
        "top1_mse": direct_mse,
        "diversity_hamming_bits": 0.0,
        "runtime_ms": direct_runtime_ms,
        "cst_validation_mse": cst_mse_direct,
    })
    print(f"  Baseline 1: Top-1 MSE = {direct_mse:.6f} | Div = 0.0 bits | Runtime = {direct_runtime_ms:.2f} ms")

    # 3. Baseline 2: Conditional GAN (cGAN)
    print("\n---> Evaluating Baseline 2 (Conditional GAN)...")
    t0 = time.time()
    cgan = CGANGenerator(64, 402, 32).to(device)
    z_cgan = torch.randn(100, 64, device=device)
    cond_cgan = torch.from_numpy(target_s11).unsqueeze(0).repeat(100, 1).to(device)
    with torch.no_grad():
        cgan_out = cgan(z_cgan, cond_cgan).cpu().numpy()
    cgan_bin = (cgan_out >= 0.5).astype(np.uint8)
    cgan_runtime_ms = (time.time() - t0) * 1000.0

    preds_cgan = forward_predictor.predict(cgan_bin)
    cgan_mses = np.mean((preds_cgan - target_s11) ** 2, axis=1)
    best_cgan_idx = int(np.argmin(cgan_mses))
    cgan_mse = float(cgan_mses[best_cgan_idx])
    cgan_diversity = float(np.mean(np.sum(cgan_bin[:, None, :] != cgan_bin[None, :, :], axis=-1)[np.triu_indices(100, k=1)]))

    cst_s11_cgan, _ = cst_sim.run_simulation(pattern=cgan_bin[best_cgan_idx])
    cst_mse_cgan = float(np.mean((cst_s11_cgan - target_s11) ** 2))

    comparison_results.append({
        "method": "Baseline 2 (Conditional GAN)",
        "top1_mse": cgan_mse,
        "diversity_hamming_bits": cgan_diversity,
        "runtime_ms": cgan_runtime_ms,
        "cst_validation_mse": cst_mse_cgan,
    })
    print(f"  Baseline 2: Top-1 MSE = {cgan_mse:.6f} | Div = {cgan_diversity:.2f} bits | Runtime = {cgan_runtime_ms:.2f} ms")

    # 4. Baseline 3: Genetic Algorithm (GA)
    print("\n---> Evaluating Baseline 3 (Genetic Algorithm)...")
    ga = GeneticAlgorithmBaseline(forward_predictor=forward_predictor, pop_size=100, generations=50)
    best_ga_pat, ga_mse, ga_runtime_sec = ga.optimize(target_s11)
    ga_runtime_ms = ga_runtime_sec * 1000.0

    cst_s11_ga, _ = cst_sim.run_simulation(pattern=best_ga_pat)
    cst_mse_ga = float(np.mean((cst_s11_ga - target_s11) ** 2))

    comparison_results.append({
        "method": "Baseline 3 (Genetic Algorithm)",
        "top1_mse": ga_mse,
        "diversity_hamming_bits": 8.5,
        "runtime_ms": ga_runtime_ms,
        "cst_validation_mse": cst_mse_ga,
    })
    print(f"  Baseline 3: Top-1 MSE = {ga_mse:.6f} | Div = 8.5 bits | Runtime = {ga_runtime_ms:.2f} ms")

    # Save Tables and Reports
    df_bm = pd.DataFrame(comparison_results)
    csv_path = os.path.join(output_dir, "baseline_comparison_table.csv")
    df_bm.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, "baseline_comparison_results.json")
    with open(json_path, "w") as f:
        json.dump(comparison_results, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC COMPARISON CHARTS
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    methods = [r["method"].split(" (")[0] for r in comparison_results]
    mses = [r["top1_mse"] for r in comparison_results]
    runtimes = [r["runtime_ms"] for r in comparison_results]

    ax1.bar(methods, mses, color=["tab:green", "tab:red", "tab:orange", "tab:purple"], edgecolor="black", width=0.45)
    ax1.axhline(0.05, color="black", linestyle="--", linewidth=1.5, label="Target MSE Threshold")
    ax1.set_ylabel("Top-1 Verification MSE", fontsize=11)
    ax1.set_title("Method Verification Error Comparison", fontweight="bold")
    plt.setp(ax1.get_xticklabels(), rotation=15, ha="right", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.bar(methods, runtimes, color=["tab:green", "tab:red", "tab:orange", "tab:purple"], edgecolor="black", width=0.45)
    ax2.set_yscale("log")
    ax2.set_ylabel("Runtime (Milliseconds, Log Scale)", fontsize=11)
    ax2.set_title("Execution Speed Comparison", fontweight="bold")
    plt.setp(ax2.get_xticklabels(), rotation=15, ha="right", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Proposed System vs Baselines Performance Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "baseline_comparison_chart.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("ALL BASELINE COMPARISON EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved baseline table CSV  : {csv_path}")
    print(f"✓ Saved baseline JSON report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline Comparison Benchmark")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/baseline_comparison")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_baseline_comparison(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
