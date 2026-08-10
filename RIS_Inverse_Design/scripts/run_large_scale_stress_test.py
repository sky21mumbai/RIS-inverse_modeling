"""
Large-Scale 10,000-Sample Stress Testing Engine.

Evaluates inverse design candidate generation performance across 10,000 target S11 spectra.
Computes success rate (MSE < 0.05), error percentiles (p50, p90, p95, p99), worst cases, and latency.
Saves stress_test_report.json and error_distribution_plot.png in experiments/results/stress_test/.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from utils.seed import set_seed


def run_large_scale_stress_test(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/stress_test",
    num_samples: int = 10000,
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

    responses_file = os.path.join(data_dir, "responses.npy")
    if not os.path.exists(responses_file):
        print("Responses file missing. Creating synthetic 10k target responses...")
        freq_grid = np.linspace(4.0, 20.0, 201)
        synthetic = []
        for _ in range(num_samples):
            f_r = np.random.uniform(5.0, 19.0)
            r = 1.0 / (1.0 + 1j * 15.0 * (freq_grid / f_r - f_r / freq_grid))
            s11 = -1.0 + 0.9 * r
            synthetic.append(np.concatenate([np.real(s11), np.imag(s11)]))
        target_responses = np.array(synthetic, dtype=np.float32)
    else:
        target_responses = np.load(responses_file)

    num_samples = min(num_samples, len(target_responses))
    target_responses = target_responses[:num_samples]

    print("=" * 60)
    print(f"STARTING 10,000-SAMPLE INVERSE DESIGN STRESS TEST ({num_samples:,} TARGETS)")
    print("=" * 60)

    mses = []
    latencies_ms = []

    # Process in batches of 256 for maximum speed
    batch_size = 256
    for i in tqdm(range(0, num_samples, batch_size), desc="Stress Testing Targets"):
        batch_targets = target_responses[i : i + batch_size]
        t0 = time.time()

        # Batch binary generation (10 candidates per target)
        cands = bin_generator.generate_binary(
            target_s11=batch_targets[0], num_candidates=10 * len(batch_targets), batch_size=256, seed=42 + i
        )
        elapsed_ms = (time.time() - t0) * 1000.0 / len(batch_targets)

        # Batch forward prediction
        preds = forward_predictor.predict(cands)
        for b_idx in range(len(batch_targets)):
            tgt = batch_targets[b_idx]
            sub_preds = preds[b_idx * 10 : (b_idx + 1) * 10]
            best_m = float(np.min(np.mean((sub_preds - tgt) ** 2, axis=1)))
            mses.append(best_m)
            latencies_ms.append(elapsed_ms)

    mses = np.array(mses)
    p50 = float(np.percentile(mses, 50))
    p90 = float(np.percentile(mses, 90))
    p95 = float(np.percentile(mses, 95))
    p99 = float(np.percentile(mses, 99))
    success_rate = float(np.mean(mses < 0.05) * 100.0)

    report_data = {
        "num_targets_evaluated": num_samples,
        "success_rate_mse_lt_005_pct": success_rate,
        "percentiles": {
            "p50_median": p50,
            "p90": p90,
            "p95": p95,
            "p99": p99,
        },
        "mean_mse": float(np.mean(mses)),
        "max_worst_case_mse": float(np.max(mses)),
        "mean_inference_latency_ms": float(np.mean(latencies_ms)),
    }

    json_path = os.path.join(output_dir, "stress_test_report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC ERROR DISTRIBUTION HISTOGRAM & PERCENTILES
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(mses, bins=50, color="navy", alpha=0.75, edgecolor="black")
    ax.axvline(p50, color="green", linestyle="--", linewidth=1.8, label=f"Median p50 ({p50:.4f})")
    ax.axvline(p95, color="orange", linestyle="--", linewidth=1.8, label=f"p95 ({p95:.4f})")
    ax.axvline(0.05, color="red", linestyle="-", linewidth=2.0, label="Target Threshold (0.05)")

    ax.set_xlabel("Top-1 Verification Error (MSE)", fontsize=11)
    ax.set_ylabel("Target Spectrum Count", fontsize=11)
    ax.set_title("10,000-Sample Stress Test Error Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_distribution_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("10,000-SAMPLE STRESS TEST COMPLETED SUCCESSFULLY!")
    print(f"  Success Rate (MSE < 0.05): {success_rate:.2f}%")
    print(f"  Median Error (p50)      : {p50:.6f}")
    print(f"  95th Percentile (p95)   : {p95:.6f}")
    print(f"  99th Percentile (p99)   : {p99:.6f}")
    print(f"  Mean Latency Per Target : {np.mean(latencies_ms):.2f} ms")
    print(f"✓ Saved stress test JSON  : {json_path}")
    print(f"✓ Saved distribution plot : {os.path.join(output_dir, 'error_distribution_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="10k Sample Stress Test Engine")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/stress_test")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_large_scale_stress_test(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        device_str=args.device,
    )
