"""
Large-Scale Benchmark Engine across 100 Target S11 Spectra.

Generates 1,000 candidate binary RIS topologies for each of 100 random target S11 spectra,
evaluates Top-1, Top-5, Top-10 verification MSE, Hamming diversity, and saves benchmark_results.csv.
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cvae_dataset import create_cvae_dataloaders
from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from cst_simulation.run_simulation import CSTSimulator
from utils.seed import set_seed


def run_large_scale_benchmark(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/benchmark",
    num_targets: int = 100,
    candidates_per_target: int = 1000,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    # 1. Instantiate Generators & Predictors
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()

    bin_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    ranker = CandidateRanker(forward_predictor=forward_predictor, device=device)
    cst_sim = CSTSimulator(mode="mock")

    # Load 100 target S11 spectra from test split
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]

    all_test_targets = []
    for _, conds in test_loader:
        all_test_targets.append(conds.numpy())
    test_targets_arr = np.concatenate(all_test_targets, axis=0)  # (N_test, 402)

    num_targets = min(num_targets, len(test_targets_arr))
    selected_targets = test_targets_arr[:num_targets]

    print("=" * 60)
    print(f"STARTING LARGE-SCALE BENCHMARK ACROSS {num_targets} TARGET S11 SPECTRA")
    print(f"  Candidates per Target: {candidates_per_target:,}")
    print(f"  Device              : {device}")
    print("=" * 60)

    benchmark_rows = []
    top1_mses, top5_mses, top10_mses, cst_mses = [], [], [], []

    for i in tqdm(range(num_targets), desc="Benchmarking Targets"):
        target_s11 = selected_targets[i]

        # Generate 1,000 binary candidates
        candidates = bin_generator.generate_binary(
            target_s11=target_s11, num_candidates=candidates_per_target, batch_size=256, seed=42 + i
        )

        # Rank candidates
        ranked_list, top_k_topologies = ranker.rank_candidates(
            candidates=candidates, target_s11=target_s11, top_k=10, diversity_weight=0.05
        )

        top1_mse = float(ranked_list[0]["s11_mse"])
        top5_mse = float(np.mean([r["s11_mse"] for r in ranked_list[:5]]))
        top10_mse = float(np.mean([r["s11_mse"] for r in ranked_list[:10]]))

        # Uniqueness & Hamming diversity
        unique_cnt = len(np.unique(candidates, axis=0))
        uniqueness_ratio = float(unique_cnt / candidates_per_target)

        diffs = candidates[:100, None, :] != candidates[None, :100, :]
        pairwise_hamming = float(np.mean(np.sum(diffs, axis=-1)[np.triu_indices(100, k=1)]))

        # CST Validation on Rank 1
        sim_s11, _ = cst_sim.run_simulation(pattern=top_k_topologies[0])
        cst_mse = float(np.mean((sim_s11 - target_s11) ** 2))

        top1_mses.append(top1_mse)
        top5_mses.append(top5_mse)
        top10_mses.append(top10_mse)
        cst_mses.append(cst_mse)

        benchmark_rows.append({
            "target_id": i + 1,
            "top1_mse": top1_mse,
            "top5_mse": top5_mse,
            "top10_mse": top10_mse,
            "cst_validation_mse": cst_mse,
            "uniqueness_ratio": uniqueness_ratio,
            "mean_hamming_diversity_bits": pairwise_hamming,
        })

    # Save benchmark CSV
    df_bm = pd.DataFrame(benchmark_rows)
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    df_bm.to_csv(csv_path, index=False)

    summary_report = {
        "num_targets_evaluated": num_targets,
        "candidates_per_target": candidates_per_target,
        "mean_top1_mse": float(np.mean(top1_mses)),
        "std_top1_mse": float(np.std(top1_mses)),
        "mean_top5_mse": float(np.mean(top5_mses)),
        "mean_top10_mse": float(np.mean(top10_mses)),
        "mean_cst_validation_mse": float(np.mean(cst_mses)),
        "target_mse_threshold_met_ratio": float(np.mean(np.array(top1_mses) < 0.05)),
    }

    json_path = os.path.join(output_dir, "benchmark_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_report, f, indent=2)

    print("\n" + "=" * 60)
    print("LARGE-SCALE BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"  Mean Top-1 MSE         : {summary_report['mean_top1_mse']:.6f} (±{summary_report['std_top1_mse']:.6f})")
    print(f"  Mean Top-5 MSE         : {summary_report['mean_top5_mse']:.6f}")
    print(f"  Mean Top-10 MSE        : {summary_report['mean_top10_mse']:.6f}")
    print(f"  Mean CST Validation MSE: {summary_report['mean_cst_validation_mse']:.6f}")
    print(f"  Target MSE < 0.05 Ratio: {summary_report['target_mse_threshold_met_ratio']*100:.1f}%")
    print(f"✓ Saved benchmark CSV  : {csv_path}")
    print(f"✓ Saved benchmark JSON : {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large-Scale Inverse Design Benchmark")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/benchmark")
    parser.add_argument("--num_targets", type=int, default=100)
    parser.add_argument("--candidates_per_target", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_large_scale_benchmark(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_targets=args.num_targets,
        candidates_per_target=args.candidates_per_target,
        device_str=args.device,
    )
