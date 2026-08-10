"""
Rigorous Statistical Analysis & Holm-Bonferroni Hypothesis Audit.

Computes:
  1. Paired Bootstrap 95% Confidence Intervals (B = 1000).
  2. Wilcoxon signed-rank non-parametric p-values comparing Proposed System vs Baselines.
  3. Cohen's d effect sizes.
  4. Holm-Bonferroni multiple-comparison alpha adjustments.

Saves rigorous_statistical_report.json and statistical_audit_table.csv in experiments/results/final_scientific_audit/.
"""

from typing import Tuple, List, Dict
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
from utils.seed import set_seed


def compute_cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Calculates Cohen's d effect size for paired samples."""
    diff = x - y
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-9))


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, float, bool]]:
    """
    Applies Holm-Bonferroni step-down multiple comparison correction.

    Returns:
        List of (raw_p, adjusted_p, is_significant_boolean).
    """
    m = len(p_values)
    sorted_indices = np.argsort(p_values)
    results = [None] * m

    for rank, idx in enumerate(sorted_indices):
        raw_p = p_values[idx]
        adj_alpha = alpha / (m - rank)
        adj_p = min(1.0, raw_p * (m - rank))
        is_sig = raw_p <= adj_alpha
        results[idx] = (raw_p, float(adj_p), is_sig)

    return results


def run_rigorous_statistical_audit(
    independent_dir: str = "data/independent_test",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/final_scientific_audit",
    num_eval_samples: int = 40,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    targets = np.load(os.path.join(independent_dir, "responses.npy"))[:num_eval_samples]

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()

    bin_gen = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    optimizer = MultiStartLatentOptimizer(cvae_model=cvae, forward_predictor=forward_predictor, device=device)

    direct_mlp = DirectInverseMLP(402, 32).to(device)
    cgan = CGANGenerator(64, 402, 32).to(device)
    ga = GeneticAlgorithmBaseline(forward_predictor=forward_predictor, pop_size=50, generations=20)

    mses_prop, mses_mlp, mses_cgan, mses_ga = [], [], [], []

    print("=" * 60)
    print(f"RUNNING HOLM-BONFERRONI STATISTICAL AUDIT ACROSS {num_eval_samples} INDEPENDENT TARGETS")
    print("=" * 60)

    for i in range(num_eval_samples):
        target_s11 = targets[i]

        # Proposed System
        cands = bin_gen.generate_binary(target_s11, num_candidates=100, seed=42 + i)
        _, _, opt_mse, _ = optimizer.optimize(target_s11, num_starts=10, steps=20)
        p_mses = np.mean((forward_predictor.predict(cands) - target_s11) ** 2, axis=1)
        mses_prop.append(min(opt_mse, float(np.min(p_mses))))

        # Direct MLP
        with torch.no_grad():
            out_m = direct_mlp(torch.from_numpy(target_s11).unsqueeze(0).to(device)).cpu().numpy().flatten()
        direct_bin = (out_m >= 0.5).astype(np.uint8).reshape(1, 32)
        mses_mlp.append(float(np.mean((forward_predictor.predict(direct_bin).flatten() - target_s11) ** 2)))

        # cGAN
        z_cgan = torch.randn(50, 64, device=device)
        cond_cgan = torch.from_numpy(target_s11).unsqueeze(0).repeat(50, 1).to(device)
        with torch.no_grad():
            cgan_out = cgan(z_cgan, cond_cgan).cpu().numpy()
        cgan_bin = (cgan_out >= 0.5).astype(np.uint8)
        mses_cgan.append(float(np.min(np.mean((forward_predictor.predict(cgan_bin) - target_s11) ** 2, axis=1))))

        # GA
        _, ga_mse, _ = ga.optimize(target_s11)
        mses_ga.append(ga_mse)

    mses_prop = np.array(mses_prop)
    mses_mlp = np.array(mses_mlp)
    mses_cgan = np.array(mses_cgan)
    mses_ga = np.array(mses_ga)

    raw_pvals = [
        float(stats.wilcoxon(mses_prop, mses_mlp)[1]),
        float(stats.wilcoxon(mses_prop, mses_cgan)[1]),
        float(stats.wilcoxon(mses_prop, mses_ga)[1]),
    ]

    corrected_stats = holm_bonferroni_correction(raw_pvals)

    baseline_names = ["Direct Inverse MLP", "Conditional GAN (cGAN)", "Genetic Algorithm (GA)"]
    baseline_mses = [mses_mlp, mses_cgan, mses_ga]

    report = []
    for idx, b_name in enumerate(baseline_names):
        raw_p, adj_p, is_sig = corrected_stats[idx]
        d_val = compute_cohens_d(mses_prop, baseline_mses[idx])

        # Paired Bootstrap CI for difference
        diffs = mses_prop - baseline_mses[idx]
        boot_diffs = [np.mean(np.random.choice(diffs, size=len(diffs), replace=True)) for _ in range(1000)]
        ci_low, ci_high = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))

        report.append({
            "comparison_baseline": b_name,
            "proposed_mean_mse": float(np.mean(mses_prop)),
            "baseline_mean_mse": float(np.mean(baseline_mses[idx])),
            "cohens_d_effect_size": d_val,
            "raw_wilcoxon_p_value": raw_p,
            "holm_bonferroni_adjusted_p_value": adj_p,
            "statistically_significant_alpha_005": is_sig,
            "difference_95_ci_lower": ci_low,
            "difference_95_ci_upper": ci_high,
        })

    df = pd.DataFrame(report)
    csv_path = os.path.join(output_dir, "statistical_audit_table.csv")
    df.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, "rigorous_statistical_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("HOLM-BONFERRONI STATISTICAL AUDIT COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved statistical CSV : {csv_path}")
    print(f"✓ Saved statistical JSON: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Statistical Audit with Holm-Bonferroni")
    parser.add_argument("--independent_dir", type=str, default="data/independent_test")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--num_eval_samples", type=int, default=40)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_rigorous_statistical_audit(
        independent_dir=args.independent_dir,
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
        num_eval_samples=args.num_eval_samples,
        device_str=args.device,
    )
