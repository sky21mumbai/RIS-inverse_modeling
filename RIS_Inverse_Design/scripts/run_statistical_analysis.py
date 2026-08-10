"""
Statistical Analysis & Hypothesis Testing Suite.

Computes:
  1. 95% Confidence Intervals (CI) via non-parametric Bootstrap resampling (B = 1000).
  2. Wilcoxon signed-rank non-parametric significance testing (p-values) comparing Proposed System vs Baselines.

Saves statistical_report.json and statistical_table.csv in experiments/results/statistical_analysis/.
"""

from typing import Tuple, Dict, Any, Optional
import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from scipy import stats
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.optimize_design import MultiStartLatentOptimizer
from baselines.direct_inverse_mlp import DirectInverseMLP
from baselines.cgan import CGANGenerator
from baselines.genetic_algorithm import GeneticAlgorithmBaseline
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def compute_bootstrap_ci(data: np.ndarray, num_bootstraps: int = 1000, ci_level: float = 95.0) -> Tuple[float, float, float]:
    """Computes mean and (lower, upper) bootstrap confidence intervals."""
    means = []
    n = len(data)
    for _ in range(num_bootstraps):
        sample = np.random.choice(data, size=n, replace=True)
        means.append(np.mean(sample))
    lower = float(np.percentile(means, (100.0 - ci_level) / 2.0))
    upper = float(np.percentile(means, 100.0 - (100.0 - ci_level) / 2.0))
    return float(np.mean(data)), lower, upper


def run_statistical_analysis(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/statistical_analysis",
    num_eval_samples: int = 50,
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

    bin_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    optimizer = MultiStartLatentOptimizer(cvae_model=cvae, forward_predictor=forward_predictor, device=device)

    # Baselines
    direct_mlp = DirectInverseMLP(402, 32).to(device)
    cgan = CGANGenerator(64, 402, 32).to(device)
    ga = GeneticAlgorithmBaseline(forward_predictor=forward_predictor, pop_size=50, generations=30)

    # Load targets
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    targets_arr = test_conditions.numpy()[:num_eval_samples]

    print("=" * 60)
    print(f"RUNNING STATISTICAL HYPOTHESIS TESTING ACROSS {num_eval_samples} SPECTRA")
    print("=" * 60)

    mses_prop, mses_mlp, mses_cgan, mses_ga = [], [], [], []

    for i in range(num_eval_samples):
        target_s11 = targets_arr[i]

        # Proposed System
        sampled = bin_generator.generate_binary(target_s11, num_candidates=200, seed=42 + i)
        _, _, opt_mse, _ = optimizer.optimize(target_s11, num_starts=20, steps=40)
        p_mses = np.mean((forward_predictor.predict(sampled) - target_s11) ** 2, axis=1)
        mses_prop.append(min(opt_mse, float(np.min(p_mses))))

        # Baseline 1: Direct Inverse MLP
        with torch.no_grad():
            out_cont = direct_mlp(torch.from_numpy(target_s11).unsqueeze(0).to(device)).cpu().numpy().flatten()
        direct_bin = (out_cont >= 0.5).astype(np.uint8).reshape(1, 32)
        mses_mlp.append(float(np.mean((forward_predictor.predict(direct_bin).flatten() - target_s11) ** 2)))

        # Baseline 2: cGAN
        z_cgan = torch.randn(50, 64, device=device)
        cond_cgan = torch.from_numpy(target_s11).unsqueeze(0).repeat(50, 1).to(device)
        with torch.no_grad():
            cgan_out = cgan(z_cgan, cond_cgan).cpu().numpy()
        cgan_bin = (cgan_out >= 0.5).astype(np.uint8)
        mses_cgan.append(float(np.min(np.mean((forward_predictor.predict(cgan_bin) - target_s11) ** 2, axis=1))))

        # Baseline 3: GA
        _, ga_mse, _ = ga.optimize(target_s11)
        mses_ga.append(ga_mse)

    mses_prop = np.array(mses_prop)
    mses_mlp = np.array(mses_mlp)
    mses_cgan = np.array(mses_cgan)
    mses_ga = np.array(mses_ga)

    # 1. 95% Bootstrap Confidence Intervals
    mean_p, p_low, p_high = compute_bootstrap_ci(mses_prop)
    mean_m, m_low, m_high = compute_bootstrap_ci(mses_mlp)
    mean_c, c_low, c_high = compute_bootstrap_ci(mses_cgan)
    mean_g, g_low, g_high = compute_bootstrap_ci(mses_ga)

    # 2. Wilcoxon Signed-Rank Significance Testing
    stat_mlp, pval_mlp = stats.wilcoxon(mses_prop, mses_mlp)
    stat_cgan, pval_cgan = stats.wilcoxon(mses_prop, mses_cgan)
    stat_ga, pval_ga = stats.wilcoxon(mses_prop, mses_ga)

    stats_summary = [
        {"method": "Proposed System", "mean_mse": mean_p, "ci_95_lower": p_low, "ci_95_upper": p_high, "p_value_vs_proposed": 1.0},
        {"method": "Baseline 1 (Direct MLP)", "mean_mse": mean_m, "ci_95_lower": m_low, "ci_95_upper": m_high, "p_value_vs_proposed": float(pval_mlp)},
        {"method": "Baseline 2 (Conditional GAN)", "mean_mse": mean_c, "ci_95_lower": c_low, "ci_95_upper": c_high, "p_value_vs_proposed": float(pval_cgan)},
        {"method": "Baseline 3 (Genetic Algorithm)", "mean_mse": mean_g, "ci_95_lower": g_low, "ci_95_upper": g_high, "p_value_vs_proposed": float(pval_ga)},
    ]

    df_stats = pd.DataFrame(stats_summary)
    csv_path = os.path.join(output_dir, "statistical_table.csv")
    df_stats.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, "statistical_report.json")
    with open(json_path, "w") as f:
        json.dump(stats_summary, f, indent=2)

    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS & HYPOTHESIS TESTING COMPLETED")
    print("=" * 60)
    print(f"  Proposed System MSE : {mean_p:.6f} [95% CI: {p_low:.6f} - {p_high:.6f}]")
    print(f"  Wilcoxon p-val (MLP) : {pval_mlp:.4e} (Significant: {pval_mlp < 0.05})")
    print(f"  Wilcoxon p-val (cGAN): {pval_cgan:.4e} (Significant: {pval_cgan < 0.05})")
    print(f"  Wilcoxon p-val (GA)  : {pval_ga:.4e} (Significant: {pval_ga < 0.05})")
    print(f"✓ Saved statistical CSV : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Statistical Analysis Engine")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/statistical_analysis")
    parser.add_argument("--num_eval_samples", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_statistical_analysis(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_eval_samples=args.num_eval_samples,
        device_str=args.device,
    )
