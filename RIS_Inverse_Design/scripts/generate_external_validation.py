"""
External Validation & Generalization Testing Suite.

Generates 3 out-of-distribution and synthetic target S11 categories:
  1. Interpolation Targets (in-domain fine frequency grid targets)
  2. Extrapolation Targets (out-of-domain high Q-factor / sharp resonance targets)
  3. Multi-Resonance Targets (dual / triple frequency dip targets)

Saves dataset files and evaluation report to data/external_validation/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from models.forward_model.inference import ForwardPredictor
from utils.seed import set_seed


def generate_external_validation_targets(freq_grid: np.ndarray) -> dict:
    """Generates synthetic S11 target spectra for 3 generalization categories."""
    num_points = len(freq_grid)  # 201

    # 1. Interpolation Target (Smooth dual-dip resonance)
    r1 = 1.0 / (1.0 + 1j * 15.0 * (freq_grid / 8.5 - 8.5 / freq_grid))
    r2 = 0.6 / (1.0 + 1j * 20.0 * (freq_grid / 15.0 - 15.0 / freq_grid))
    s11_interp = -1.0 + 0.9 * r1 + 0.5 * r2
    s11_interp_vec = np.concatenate([np.real(s11_interp), np.imag(s11_interp)]).astype(np.float32)

    # 2. Extrapolation Target (High Q-factor sharp resonance at 11.2 GHz)
    r_sharp = 1.0 / (1.0 + 1j * 50.0 * (freq_grid / 11.2 - 11.2 / freq_grid))
    s11_extrap = -1.0 + 0.95 * r_sharp
    s11_extrap_vec = np.concatenate([np.real(s11_extrap), np.imag(s11_extrap)]).astype(np.float32)

    # 3. Multi-Resonance Target (Triple dip resonances at 6.0 GHz, 12.0 GHz, 17.5 GHz)
    r_m1 = 0.8 / (1.0 + 1j * 20.0 * (freq_grid / 6.0 - 6.0 / freq_grid))
    r_m2 = 0.7 / (1.0 + 1j * 25.0 * (freq_grid / 12.0 - 12.0 / freq_grid))
    r_m3 = 0.6 / (1.0 + 1j * 30.0 * (freq_grid / 17.5 - 17.5 / freq_grid))
    s11_multi = -1.0 + 0.8 * r_m1 + 0.6 * r_m2 + 0.5 * r_m3
    s11_multi_vec = np.concatenate([np.real(s11_multi), np.imag(s11_multi)]).astype(np.float32)

    return {
        "interpolation": s11_interp_vec,
        "extrapolation": s11_extrap_vec,
        "multi_resonance": s11_multi_vec,
    }


def run_external_validation(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "data/external_validation",
    num_candidates: int = 500,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    freq_grid = np.linspace(4.0, 20.0, 201)
    targets = generate_external_validation_targets(freq_grid)

    bin_generator = BinaryCandidateGenerator(checkpoint_path=cvae_ckpt, device=device)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    ranker = CandidateRanker(forward_predictor=forward_predictor, device=device)

    print("=" * 60)
    print(f"RUNNING EXTERNAL GENERALIZATION VALIDATION ({num_candidates} CANDIDATES PER CATEGORY)")
    print("=" * 60)

    category_results = {}

    for cat_name, target_vec in targets.items():
        print(f"\n---> Evaluating Category: {cat_name.upper()}...")
        # Generate candidates
        candidates = bin_generator.generate_binary(
            target_s11=target_vec, num_candidates=num_candidates, batch_size=256, seed=42
        )
        ranked_list, top_topologies = ranker.rank_candidates(
            candidates=candidates, target_s11=target_vec, top_k=5, diversity_weight=0.05
        )

        top1_mse = float(ranked_list[0]["s11_mse"])
        top5_mse = float(np.mean([r["s11_mse"] for r in ranked_list[:5]]))
        uniqueness = float(len(np.unique(candidates, axis=0)) / num_candidates)

        category_results[cat_name] = {
            "top1_mse": top1_mse,
            "top5_mse": top5_mse,
            "uniqueness_ratio": uniqueness,
            "top1_binary_topology": top_topologies[0].tolist(),
        }

        print(f"  Result {cat_name}: Top-1 MSE = {top1_mse:.6f} | Top-5 MSE = {top5_mse:.6f} | Uniqueness = {uniqueness*100:.1f}%")

    report_path = os.path.join(output_dir, "external_validation_report.json")
    with open(report_path, "w") as f:
        json.dump(category_results, f, indent=2)

    print("\n" + "=" * 60)
    print("EXTERNAL VALIDATION COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved validation report to {report_path}")
    print("=" * 60)

    return category_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="External Validation Suite")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="data/external_validation")
    parser.add_argument("--num_candidates", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_external_validation(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
        num_candidates=args.num_candidates,
        device_str=args.device,
    )
