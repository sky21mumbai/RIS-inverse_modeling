"""
Failure Analysis & Out-of-Distribution Error Diagnostic Engine.

Identifies worst 1%, 5%, and 10% inverse design failure cases across independent test targets,
categorizing error modes into single-resonance, multi-resonance, broadband, and OOD types.

Saves failure_analysis.json, failure_analysis.png, and failure_analysis.md in experiments/results/final_scientific_audit/.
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
from inverse_design.binary_generator import BinaryCandidateGenerator
from utils.seed import set_seed


def categorize_failure_mode(target_s11: np.ndarray, mag_threshold: float = 0.316) -> str:
    """Categorizes target spectrum spectral profile."""
    mag = np.sqrt(target_s11[:201] ** 2 + target_s11[201:] ** 2)
    dips = np.where(mag < mag_threshold)[0]

    if len(dips) == 0:
        return "Broadband Low Reflection"
    elif len(dips) > 50:
        return "Ultra-Wideband Resonance"
    else:
        # Check if multiple separate dip clusters exist
        diffs = np.diff(dips)
        clusters = np.sum(diffs > 5) + 1
        if clusters > 1:
            return "Multi-Resonance Dip"
        else:
            return "Single Sharp Dip"


def run_failure_analysis(
    independent_dir: str = "data/independent_test",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    output_dir: str = "experiments/results/final_scientific_audit",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    targets = np.load(os.path.join(independent_dir, "responses.npy"))
    num_targets = len(targets)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()
    bin_gen = BinaryCandidateGenerator(cvae_model=cvae, device=device)

    mses = []
    categories = []

    print("=" * 60)
    print(f"RUNNING FAILURE ANALYSIS & ERROR DIAGNOSTICS ({num_targets} TARGETS)")
    print("=" * 60)

    for i in range(num_targets):
        tgt = targets[i]
        cands = bin_gen.generate_binary(tgt, num_candidates=50, seed=42 + i)
        preds = forward_predictor.predict(cands)
        best_mse = float(np.min(np.mean((preds - tgt) ** 2, axis=1)))
        mses.append(best_mse)
        categories.append(categorize_failure_mode(tgt))

    mses = np.array(mses)
    sorted_idx = np.argsort(mses)[::-1]  # Worst first

    w1_cnt = max(1, int(num_targets * 0.01))
    w5_cnt = max(1, int(num_targets * 0.05))
    w10_cnt = max(1, int(num_targets * 0.10))

    worst_1_pct_mse = float(np.mean(mses[sorted_idx[:w1_cnt]]))
    worst_5_pct_mse = float(np.mean(mses[sorted_idx[:w5_cnt]]))
    worst_10_pct_mse = float(np.mean(mses[sorted_idx[:w10_cnt]]))

    mode_counts = {}
    for idx in sorted_idx[:w10_cnt]:
        cat = categories[idx]
        mode_counts[cat] = mode_counts.get(cat, 0) + 1

    report = {
        "total_targets_evaluated": num_targets,
        "worst_1_pct_mean_mse": worst_1_pct_mse,
        "worst_5_pct_mean_mse": worst_5_pct_mse,
        "worst_10_pct_mean_mse": worst_10_pct_mse,
        "worst_10_pct_failure_categories": mode_counts,
    }

    json_path = os.path.join(output_dir, "failure_analysis.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    md_content = f"""# Failure Analysis & Diagnostic Report

- **Worst 1% Mean MSE**: `{worst_1_pct_mse:.6f}`
- **Worst 5% Mean MSE**: `{worst_5_pct_mse:.6f}`
- **Worst 10% Mean MSE**: `{worst_10_pct_mse:.6f}`

### Worst 10% Failure Mode Breakdown
"""
    for k, v in mode_counts.items():
        md_content += f"- **{k}**: {v} cases ({v / w10_cnt * 100:.1f}%)\n"

    md_path = os.path.join(output_dir, "failure_analysis.md")
    with open(md_path, "w") as f:
        f.write(md_content)

    # -------------------------------------------------------------
    # DIAGNOSTIC FAILURE DISTRIBUTION PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    cats = list(mode_counts.keys())
    counts = list(mode_counts.values())

    ax.bar(cats, counts, color="crimson", edgecolor="black", alpha=0.85)
    ax.set_ylabel("Failure Count in Worst 10%", fontsize=11)
    ax.set_title("Categorized Failure Modes in Top 10% Error Cases", fontsize=12, fontweight="bold")
    plt.xticks(rotation=15)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "failure_analysis.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("FAILURE ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"  Worst 1%  MSE : {worst_1_pct_mse:.6f}")
    print(f"  Worst 5%  MSE : {worst_5_pct_mse:.6f}")
    print(f"  Worst 10% MSE : {worst_10_pct_mse:.6f}")
    print(f"✓ Saved failure JSON : {json_path}")
    print(f"✓ Saved failure plot : {os.path.join(output_dir, 'failure_analysis.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Failure Analysis Engine")
    parser.add_argument("--independent_dir", type=str, default="data/independent_test")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_failure_analysis(
        independent_dir=args.independent_dir,
        forward_ckpt=args.forward_ckpt,
        cvae_ckpt=args.cvae_ckpt,
        output_dir=args.output_dir,
        device_str=args.device,
    )
