"""
Generate Candidate RIS Topologies for Target S11 Spectrum.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import numpy as np
import torch

from models.forward_model.inference import ForwardPredictor
from inverse_design.generate_candidates import CandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from utils.visualization import plot_ris_topology, plot_s11_comparison


def main():
    parser = argparse.ArgumentParser(description="Generate RIS topologies for target S11.")
    parser.add_argument("--num_candidates", type=int, default=20, help="Number of candidates to sample.")
    parser.add_argument("--target_idx", type=int, default=0, help="Target index from processed dataset.")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae_model.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data_path = "data/processed/responses.npy"
    if not os.path.exists(data_path):
        print("Dataset responses.npy not found. Generating mock responses...")
        os.system("python scripts/prepare_dataset.py")

    responses = np.load(data_path)
    target_s11 = responses[args.target_idx]

    print(f"Target S11 index {args.target_idx} selected (shape {target_s11.shape}).")

    generator = CandidateGenerator(checkpoint_path=args.cvae_ckpt if os.path.exists(args.cvae_ckpt) else None)
    forward_pred = ForwardPredictor(checkpoint_path=args.forward_ckpt if os.path.exists(args.forward_ckpt) else None)
    ranker = CandidateRanker(forward_predictor=forward_pred, mse_threshold=0.03)

    print(f"Sampling {args.num_candidates} candidate structures...")
    candidates = generator.generate(target_s11, num_candidates=args.num_candidates)

    print("Ranking candidates via Forward Model self-checking...")
    ranked = ranker.rank(candidates, target_s11)

    best = ranked[0]
    print(f"Best Candidate (Rank 1): MSE = {best['mse']:.6f} | Threshold Passed: {best['passed_threshold']}")

    # Save results
    np.save(os.path.join(args.output_dir, "best_candidate.npy"), best["pattern"])
    plot_ris_topology(best["pattern"], save_path=os.path.join(args.output_dir, "best_topology.png"))
    plot_s11_comparison(
        target_s11=target_s11,
        pred_s11=best["predicted_s11"],
        save_path=os.path.join(args.output_dir, "s11_comparison.png"),
    )
    print(f"Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
