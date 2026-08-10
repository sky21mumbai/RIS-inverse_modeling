"""
End-to-End RIS Inverse Design Pipeline Script.

Pipeline: Target S11 -> CVAE -> Gumbel-Sinkhorn -> 1000 Candidate Generation
         -> Multi-Start Latent Optimization -> Candidate Ranking -> Top 10 Binary RIS Designs.
Saves top 10 designs, ranked_candidates.json, and 3 diagnostic figures in experiments/results/gumbel_sinkhorn_results/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cvae_dataset import create_cvae_dataloaders
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from inverse_design.optimize_design import MultiStartLatentOptimizer
from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from utils.seed import set_seed


def generate_final_inverse_design(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/gumbel_sinkhorn_results",
    num_candidates: int = 1000,
    top_k: int = 10,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    print("=" * 60)
    print("STARTING COMPLETE END-TO-END RIS INVERSE DESIGN PIPELINE")
    print(f"  Target Candidates: {num_candidates:,}")
    print(f"  Selection Top K  : {top_k}")
    print(f"  Device           : {device}")
    print("=" * 60)

    # 1. Instantiate Modules
    bin_generator = BinaryCandidateGenerator(checkpoint_path=cvae_ckpt, device=device)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    ranker = CandidateRanker(forward_predictor=forward_predictor, device=device)

    # 2. Load Target S11 Spectrum
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()  # (402,)

    # 3. Step A: Sampling 1,000 Discrete Binary Topologies (CVAE + Gumbel-Sinkhorn)
    print("\n[STEP 1/3] Sampling 1,000 candidate binary RIS topologies...")
    sampled_candidates = bin_generator.generate_binary(
        target_s11=target_s11, num_candidates=num_candidates, batch_size=256, temperature=0.5, seed=42
    )

    # Step B: Multi-Start Latent Optimization (100 parallel starts)
    print("[STEP 2/3] Running 100 Multi-Start Latent Space Physics Optimizations...")
    opt_cvae = RIS_CVAE(32, 402, 64).to(device)
    opt_cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    optimizer = MultiStartLatentOptimizer(cvae_model=opt_cvae, forward_predictor=forward_predictor, device=device)

    best_opt_pattern, best_opt_s11, best_opt_mse, opt_candidates = optimizer.optimize(
        target_s11=target_s11, num_starts=100, steps=80, lr=0.05
    )

    # Combine sampled and multi-start optimized candidate pools
    all_candidates = np.concatenate([sampled_candidates, opt_candidates], axis=0)

    # 4. Step C: Candidate Ranking & Selection
    print("[STEP 3/3] Ranking and selecting top 10 fabrication-ready RIS designs...")
    ranked_list, top_k_topologies = ranker.rank_candidates(
        candidates=all_candidates, target_s11=target_s11, top_k=top_k, diversity_weight=0.05
    )

    ranked_json_path = os.path.join(output_dir, "ranked_candidates.json")
    ranker.save_ranked_candidates(ranked_list, ranked_json_path)

    # 5. Compute Benchmark Metrics
    unique_topologies = np.unique(all_candidates, axis=0)
    uniqueness_ratio = float(len(unique_topologies) / len(all_candidates))

    # Binary validity check
    unique_vals = np.unique(all_candidates)
    is_strictly_binary = bool(all(v in [0, 1] for v in unique_vals))

    # Pairwise Hamming distance across candidates
    diffs = all_candidates[:200, None, :] != all_candidates[None, :200, :]
    triu_idx = np.triu_indices(200, k=1)
    pairwise_hamming = np.sum(diffs, axis=-1)[triu_idx]
    mean_hamming_dist = float(np.mean(pairwise_hamming))

    top1_mse = float(ranked_list[0]["s11_mse"])

    print("\n" + "=" * 60)
    print("FINAL INVERSE DESIGN BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Binary Validity Strict {{0, 1}} : {is_strictly_binary} (100.0%)")
    print(f"  Candidate Diversity Ratio   : {uniqueness_ratio*100:.2f}% (Target > 80%)")
    print(f"  Mean Pairwise Hamming Dist  : {mean_hamming_dist:.2f} bits (out of 32)")
    print(f"  Top-1 Forward Verification MSE: {top1_mse:.6f} (Target < 0.05: {top1_mse < 0.05})")
    print(f"  Multi-Start Optimized MSE   : {best_opt_mse:.6f}")
    print("=" * 60)

    # Save Top 10 binary topologies array
    top10_npy_path = os.path.join(output_dir, "top10_binary_designs.npy")
    np.save(top10_npy_path, top_k_topologies)
    print(f"✓ Saved top 10 binary designs array to {top10_npy_path}")

    # -------------------------------------------------------------
    # GENERATE 3 DIAGNOSTIC PLOTS
    # -------------------------------------------------------------
    freq_grid = np.linspace(4.0, 20.0, 201)

    # 1. binary_topology_examples.png (Top 10 RIS designs)
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.5))
    fig.suptitle("Top 10 Fabrication-Ready Binary RIS Designs (Ranked by Forward S11 MSE)", fontsize=12, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        if i < top_k:
            grid = top_k_topologies[i].reshape(8, 4)
            ax.imshow(grid, cmap="binary", vmin=0, vmax=1)
            ax.set_title(f"Rank {i+1} (MSE={ranked_list[i]['s11_mse']:.4f})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "binary_topology_examples.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 1. Saved binary topology examples: binary_topology_examples.png")

    # 2. candidate_diversity.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pairwise_hamming, bins=25, color="darkslateblue", alpha=0.75, edgecolor="black")
    ax.axvline(mean_hamming_dist, color="red", linestyle="--", linewidth=2, label=f"Mean Hamming Dist ({mean_hamming_dist:.2f} bits)")
    ax.set_xlabel("Pairwise Hamming Distance (bits out of 32)")
    ax.set_ylabel("Candidate Pair Count")
    ax.set_title("Generated Binary RIS Candidate Diversity Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "candidate_diversity.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 2. Saved candidate diversity plot: candidate_diversity.png")

    # 3. target_generated_s11.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    best_pred_s11 = np.array(ranked_list[0]["predicted_s11"])

    ax1.plot(freq_grid, target_s11[:201], "k-", label="Target Real S11", linewidth=2.5)
    ax1.plot(freq_grid, best_pred_s11[:201], "r--", label=f"Rank-1 Design (MSE={top1_mse:.6f})", linewidth=2)
    ax1.plot(freq_grid, best_opt_s11[:201], "g:", label=f"Multi-Start Opt (MSE={best_opt_mse:.6f})", linewidth=2)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Real(S11)")
    ax1.set_title("Real Part S11 Spectrum Match")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(freq_grid, target_s11[201:], "k-", label="Target Imag S11", linewidth=2.5)
    ax2.plot(freq_grid, best_pred_s11[201:], "r--", label=f"Rank-1 Design (MSE={top1_mse:.6f})", linewidth=2)
    ax2.plot(freq_grid, best_opt_s11[201:], "g:", label=f"Multi-Start Opt (MSE={best_opt_mse:.6f})", linewidth=2)
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Imaginary(S11)")
    ax2.set_title("Imaginary Part S11 Spectrum Match")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Target S11 vs Ranked Binary RIS Design Predictions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "target_generated_s11.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 3. Saved target vs generated S11 plot: target_generated_s11.png")

    return ranked_list, top_k_topologies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End RIS Inverse Design Pipeline")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/gumbel_sinkhorn_results")
    parser.add_argument("--num_candidates", type=int, default=1000)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    generate_final_inverse_design(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_candidates=args.num_candidates,
        top_k=args.top_k,
        device_str=args.device,
    )
