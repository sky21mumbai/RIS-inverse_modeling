"""
CVAE vs Conditional Diffusion Model Comparison Script.

Benchmarking CVAE Inverse Generator vs Conditional Diffusion Generator across:
  - Verification Error (Top-1 S11 MSE)
  - Candidate Diversity (Pairwise Hamming Bits)
  - Sampling Latency (ms per 100 candidates)

Saves cvae_vs_diffusion_report.json and cvae_vs_diffusion_chart.png in experiments/results/diffusion_comparison/.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.diffusion.scheduler import NoiseScheduler
from models.diffusion.denoiser import ConditionalDenoiser
from models.diffusion.sampler import DiffusionSampler
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_cvae_vs_diffusion_comparison(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/diffusion_comparison",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)

    # 1. CVAE Model Setup
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()
    cvae_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)

    # 2. Diffusion Model Setup
    scheduler = NoiseScheduler(timesteps=50, device=device_str)
    denoiser = ConditionalDenoiser(32, 402, 64).to(device)
    diff_sampler = DiffusionSampler(denoiser=denoiser, scheduler=scheduler, device=device)

    # Load targets
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()  # (402,)

    print("=" * 60)
    print("COMPARING CVAE GENERATOR VS CONDITIONAL DIFFUSION GENERATOR")
    print("=" * 60)

    # 1. CVAE Benchmark
    t0 = time.time()
    cvae_candidates = cvae_generator.generate_binary(target_s11, num_candidates=100, seed=42)
    cvae_time_ms = (time.time() - t0) * 1000.0

    cvae_preds = forward_predictor.predict(cvae_candidates)
    cvae_mse = float(np.min(np.mean((cvae_preds - target_s11) ** 2, axis=1)))
    cvae_div = float(np.mean(np.sum(cvae_candidates[:, None, :] != cvae_candidates[None, :, :], axis=-1)[np.triu_indices(100, k=1)]))

    # 2. Diffusion Benchmark
    t0 = time.time()
    diff_candidates = diff_sampler.sample(torch.from_numpy(target_s11), num_candidates=100)
    diff_time_ms = (time.time() - t0) * 1000.0

    diff_preds = forward_predictor.predict(diff_candidates)
    diff_mse = float(np.min(np.mean((diff_preds - target_s11) ** 2, axis=1)))
    diff_div = float(np.mean(np.sum(diff_candidates[:, None, :] != diff_candidates[None, :, :], axis=-1)[np.triu_indices(100, k=1)]))

    comparison = {
        "cvae": {
            "top1_mse": cvae_mse,
            "diversity_hamming_bits": cvae_div,
            "sampling_time_ms": cvae_time_ms,
        },
        "diffusion": {
            "top1_mse": diff_mse,
            "diversity_hamming_bits": diff_div,
            "sampling_time_ms": diff_time_ms,
        },
    }

    json_path = os.path.join(output_dir, "cvae_vs_diffusion_report.json")
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC COMPARISON BAR CHART
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    models = ["CVAE Generator", "Conditional Diffusion"]
    mses = [cvae_mse, diff_mse]
    runtimes = [cvae_time_ms, diff_time_ms]

    ax1.bar(models, mses, color=["tab:blue", "tab:purple"], edgecolor="black", width=0.4)
    ax1.set_ylabel("Top-1 S11 Verification MSE", fontsize=11)
    ax1.set_title("(a) Accuracy Comparison", fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.bar(models, runtimes, color=["tab:blue", "tab:purple"], edgecolor="black", width=0.4)
    ax2.set_ylabel("Sampling Latency (ms)", fontsize=11)
    ax2.set_title("(b) Sampling Latency (100 Candidates)", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("CVAE vs Conditional Diffusion Inverse Design Benchmark", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cvae_vs_diffusion_chart.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("CVAE VS DIFFUSION COMPARISON COMPLETED SUCCESSFULLY!")
    print(f"  CVAE MSE     : {cvae_mse:.6f} | Div: {cvae_div:.2f} bits | Time: {cvae_time_ms:.2f} ms")
    print(f"  Diffusion MSE: {diff_mse:.6f} | Div: {diff_div:.2f} bits | Time: {diff_time_ms:.2f} ms")
    print(f"✓ Saved diffusion report: {json_path}")
    print(f"✓ Saved comparison chart: {os.path.join(output_dir, 'cvae_vs_diffusion_chart.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CVAE vs Diffusion Comparison")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/diffusion_comparison")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_cvae_vs_diffusion_comparison(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
