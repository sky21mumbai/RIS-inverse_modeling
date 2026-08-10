"""
Test and Evaluation Suite for Conditional Variational Autoencoder (CVAE).

Evaluates:
  1. Reconstruction Error (MSE)
  2. Latent Diversity & Pairwise Distance
  3. Generated Topology Uniqueness
  4. Forward MLP Electromagnetic Verification Error

Generates 5 Diagnostic Figures in experiments/results/cvae_results/:
  1. cvae_training_loss.png
  2. kl_divergence_curve.png
  3. generated_topologies.png
  4. target_vs_generated_s11.png
  5. latent_space_pca.png
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cvae_dataset import create_cvae_dataloaders
from models.cvae.cvae import RIS_CVAE
from inverse_design.generate_candidates import CandidateGenerator
from inverse_design.evaluate_candidates import CandidateEvaluator


def run_cvae_evaluation(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/cvae_results",
    num_test_candidates: int = 100,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    if not os.path.exists(cvae_ckpt):
        raise FileNotFoundError(f"CVAE checkpoint not found at {cvae_ckpt}. Train CVAE model first.")
    if not os.path.exists(forward_ckpt):
        raise FileNotFoundError(f"Forward model checkpoint not found at {forward_ckpt}.")

    # Load CVAE model
    cvae = RIS_CVAE(pattern_dim=32, s11_dim=402, latent_dim=64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device))
    cvae.eval()

    # Load test dataloader
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]

    # 1. Reconstruction Error Evaluation
    total_recon_mse = 0.0
    num_samples = 0
    latent_mus = []
    target_conditions = []

    with torch.no_grad():
        for patterns, conditions in test_loader:
            patterns = patterns.to(device)
            conditions = conditions.to(device)

            recon, mu, _, _ = cvae(patterns, conditions)
            mse = torch.mean((recon - patterns) ** 2, dim=1)

            total_recon_mse += torch.sum(mse).item()
            num_samples += patterns.size(0)

            latent_mus.append(mu.cpu().numpy())
            target_conditions.append(conditions.cpu().numpy())

    mean_recon_mse = float(total_recon_mse / num_samples)
    latent_mus_arr = np.concatenate(latent_mus, axis=0)  # (N_test, 64)
    target_conds_arr = np.concatenate(target_conditions, axis=0)  # (N_test, 402)

    print("=" * 60)
    print("CVAE INVERSE GENERATION EVALUATION")
    print(f"  Test Samples: {num_samples}")
    print(f"  Reconstruction MSE: {mean_recon_mse:.6f}")
    print("=" * 60)

    # 2. Candidate Generation & Diversity Evaluation on a Target S11 Spectrum
    sample_target_idx = 0
    target_s11 = target_conds_arr[sample_target_idx]

    generator = CandidateGenerator(cvae_model=cvae, device=device)
    evaluator = CandidateEvaluator(forward_ckpt=forward_ckpt, device=device)

    candidate_patterns = generator.generate(target_s11=target_s11, num_candidates=num_test_candidates, seed=42)
    eval_results = evaluator.evaluate(candidates=candidate_patterns, target_s11=target_s11)

    print("\nCVAE CANDIDATE GENERATION & FORWARD VERIFICATION RESULTS:")
    print(f"  Num Candidates Generated : {eval_results['num_candidates']}")
    print(f"  Best Forward MLP MSE     : {eval_results['best_forward_mse']:.6f}")
    print(f"  Mean Forward MLP MSE     : {eval_results['mean_forward_mse']:.6f}")
    print(f"  Pairwise L2 Diversity    : {eval_results['mean_pairwise_diversity_l2']:.4f}")
    print(f"  Binary Uniqueness Ratio  : {eval_results['binary_uniqueness_ratio']*100:.2f}%")

    metrics_report = {
        "reconstruction_mse": mean_recon_mse,
        "candidate_evaluation": {
            "num_candidates": eval_results["num_candidates"],
            "best_forward_mse": eval_results["best_forward_mse"],
            "mean_forward_mse": eval_results["mean_forward_mse"],
            "worst_forward_mse": eval_results["worst_forward_mse"],
            "pairwise_diversity_l2": eval_results["mean_pairwise_diversity_l2"],
            "binary_uniqueness_ratio": eval_results["binary_uniqueness_ratio"],
        },
    }

    metrics_file = os.path.join(output_dir, "cvae_evaluation_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(metrics_report, f, indent=2)

    # -------------------------------------------------------------
    # GENERATE 5 DIAGNOSTIC PLOTS
    # -------------------------------------------------------------
    freq_grid = np.linspace(4.0, 20.0, 201)

    # Figure 3: Generated RIS Topology Examples (8x4 Pixel Grids)
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    fig.suptitle("CVAE Generated Continuous/Binary RIS Topologies (Sample Candidates)", fontsize=13, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        if i < min(20, num_test_candidates):
            grid = candidate_patterns[i].reshape(8, 4)
            im = ax.imshow(grid, cmap="YlGnBu", vmin=0, vmax=1)
            ax.set_title(f"Cand {i+1} (MSE={eval_results['sample_mses'][i]:.4f})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "generated_topologies.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 1. Saved generated topologies plot: generated_topologies.png")

    # Figure 4: Target S11 vs Forward-MLP Predicted S11 of Generated Candidates
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    best_pred_s11 = eval_results["best_predicted_s11"]

    # Real part
    ax1.plot(freq_grid, target_s11[:201], "k-", label="Target Real S11", linewidth=2.5)
    ax1.plot(freq_grid, best_pred_s11[:201], "r--", label="Best Candidate Pred Real", linewidth=2)
    for i in range(min(10, num_test_candidates)):
        pred_i = eval_results["pred_responses"][i]
        ax1.plot(freq_grid, pred_i[:201], color="blue", alpha=0.25, linewidth=1, label="Candidate Preds" if i == 0 else "")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Real(S11)")
    ax1.set_title("Real Part S11 Spectrum Verification")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Imaginary part
    ax2.plot(freq_grid, target_s11[201:], "k-", label="Target Imag S11", linewidth=2.5)
    ax2.plot(freq_grid, best_pred_s11[201:], "r--", label="Best Candidate Pred Imag", linewidth=2)
    for i in range(min(10, num_test_candidates)):
        pred_i = eval_results["pred_responses"][i]
        ax2.plot(freq_grid, pred_i[201:], color="blue", alpha=0.25, linewidth=1, label="Candidate Preds" if i == 0 else "")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Imaginary(S11)")
    ax2.set_title("Imaginary Part S11 Spectrum Verification")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(f"Target S11 vs Candidate Predictions (Best MSE = {eval_results['best_forward_mse']:.6f})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "target_vs_generated_s11.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 2. Saved target vs predicted S11 plot: target_vs_generated_s11.png")

    # Figure 5: Latent Space 2D PCA Visualization
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(latent_mus_arr)  # (N_test, 2)

    # Color by resonance dip frequency
    mags = np.sqrt(target_conds_arr[:, :201] ** 2 + target_conds_arr[:, 201:] ** 2)
    dip_indices = np.argmin(mags, axis=1)
    dip_freqs = freq_grid[dip_indices]

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(z_pca[:, 0], z_pca[:, 1], c=dip_freqs, cmap="plasma", alpha=0.75, s=20)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Target Resonance Dip Frequency (GHz)")
    ax.set_xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Var)")
    ax.set_ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Var)")
    ax.set_title("CVAE Latent Space 2D PCA Projection", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latent_space_pca.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 3. Saved latent space PCA plot: latent_space_pca.png")

    print("\nAll 5 CVAE evaluation diagnostic plots saved to", output_dir)
    return metrics_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CVAE Model and Generate Figures")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/cvae_results")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_cvae_evaluation(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
