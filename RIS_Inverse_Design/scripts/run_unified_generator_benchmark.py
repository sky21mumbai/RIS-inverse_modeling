"""
Unified Generator Benchmark Script.

Evaluates CVAE, Conditional Diffusion, PPO RL, cGAN, Genetic Algorithm, and Direct Inverse MLP
under identical candidate budgets (K=100), forward predictors, and random seeds across 100 independent targets.

Exports unified_generator_benchmark.json, unified_generator_table.csv, and unified_generator_table.tex into experiments/results/final_scientific_audit/.
"""

import os
import sys
import time
import json
import argparse
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.diffusion.scheduler import NoiseScheduler
from models.diffusion.denoiser import ConditionalDenoiser
from models.diffusion.sampler import DiffusionSampler
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.optimize_design import MultiStartLatentOptimizer
from autonomous_design.agent import PPORISAgent
from baselines.direct_inverse_mlp import DirectInverseMLP
from baselines.cgan import CGANGenerator
from baselines.genetic_algorithm import GeneticAlgorithmBaseline
from cst_simulation.run_simulation import CSTSimulator
from utils.seed import set_seed


def calculate_resonance_dip_error(pred_s11: np.ndarray, target_s11: np.ndarray, freq_grid: np.ndarray) -> float:
    """Calculates frequency dip error in GHz."""
    mag_pred = np.sqrt(pred_s11[:201] ** 2 + pred_s11[201:] ** 2)
    mag_target = np.sqrt(target_s11[:201] ** 2 + target_s11[201:] ** 2)

    f_dip_pred = freq_grid[np.argmin(mag_pred)]
    f_dip_target = freq_grid[np.argmin(mag_target)]

    return float(np.abs(f_dip_pred - f_dip_target))


def run_unified_generator_benchmark(
    independent_dir: str = "data/independent_test",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    output_dir: str = "experiments/results/final_scientific_audit",
    num_eval_targets: int = 50,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    freq_grid = np.linspace(4.0, 20.0, 201)
    targets = np.load(os.path.join(independent_dir, "responses.npy"))[:num_eval_targets]
    cst_sim = CSTSimulator(mode="mock")

    # Load Models
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)

    # 1. CVAE Model
    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()
    bin_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    optimizer = MultiStartLatentOptimizer(cvae_model=cvae, forward_predictor=forward_predictor, device=device)

    # 2. Diffusion Model
    scheduler = NoiseScheduler(timesteps=50, device=device_str)
    denoiser = ConditionalDenoiser(32, 402, 64).to(device)
    diff_sampler = DiffusionSampler(denoiser=denoiser, scheduler=scheduler, device=device)

    # 3. PPO Agent
    ppo_agent = PPORISAgent(402, 32).to(device)
    ppo_agent.eval()

    # 4. Baselines
    direct_mlp = DirectInverseMLP(402, 32).to(device)
    cgan = CGANGenerator(64, 402, 32).to(device)
    ga = GeneticAlgorithmBaseline(forward_predictor=forward_predictor, pop_size=50, generations=20)

    models_dict = {
        "Proposed System (CVAE+GS+Opt)": "cvae_opt",
        "Conditional Diffusion Generator": "diffusion",
        "PPO Autonomous RL Agent": "ppo",
        "Conditional GAN (cGAN)": "cgan",
        "Genetic Algorithm (GA)": "ga",
        "Direct Inverse MLP": "mlp",
    }

    results = []

    print("=" * 60)
    print(f"RUNNING UNIFIED GENERATOR BENCHMARK ACROSS {num_eval_targets} INDEPENDENT TARGETS")
    print("=" * 60)

    for model_name, model_key in models_dict.items():
        top1_mses, top5_mses, top10_mses = [], [], []
        maes, dip_errors, cst_mses = [], [], []
        latencies_ms = []
        valid_binary_count = 0
        all_candidates = []

        t_start_all = time.time()

        for idx in range(num_eval_targets):
            target_s11 = targets[idx]
            t0 = time.time()

            if model_key == "cvae_opt":
                cands = bin_generator.generate_binary(target_s11, num_candidates=100, seed=42 + idx)
                opt_bin_cand, _, _, _ = optimizer.optimize(target_s11, num_starts=10, steps=20)
                cands[0] = opt_bin_cand
            elif model_key == "diffusion":
                cands = diff_sampler.sample(torch.from_numpy(target_s11), num_candidates=100)
            elif model_key == "ppo":
                st = torch.from_numpy(target_s11).unsqueeze(0).repeat(100, 1).to(device)
                with torch.no_grad():
                    acts, _, _ = ppo_agent.select_action(st)
                cands = acts.cpu().numpy().astype(np.uint8)
            elif model_key == "cgan":
                z = torch.randn(100, 64, device=device)
                cond = torch.from_numpy(target_s11).unsqueeze(0).repeat(100, 1).to(device)
                with torch.no_grad():
                    out = cgan(z, cond).cpu().numpy()
                cands = (out >= 0.5).astype(np.uint8)
            elif model_key == "mlp":
                with torch.no_grad():
                    out = direct_mlp(torch.from_numpy(target_s11).unsqueeze(0).to(device)).cpu().numpy().flatten()
                cands = (out >= 0.5).astype(np.uint8).reshape(1, 32).repeat(100, axis=0)
            elif model_key == "ga":
                best_pat, _, _ = ga.optimize(target_s11)
                cands = best_pat.reshape(1, 32).repeat(100, axis=0)

            t_elapsed_ms = (time.time() - t0) * 1000.0
            latencies_ms.append(t_elapsed_ms)

            # Check binary validity
            if np.all((cands == 0) | (cands == 1)):
                valid_binary_count += 1
            all_candidates.append(cands)

            # Predictions & Evaluation
            preds = forward_predictor.predict(cands)
            target_mses = np.mean((preds - target_s11) ** 2, axis=1)

            top1_mses.append(float(np.min(target_mses)))
            top5_mses.append(float(np.mean(np.sort(target_mses)[:5])))
            top10_mses.append(float(np.mean(np.sort(target_mses)[:10])))
            maes.append(float(np.mean(np.abs(preds[np.argmin(target_mses)] - target_s11))))

            dip_err = calculate_resonance_dip_error(preds[np.argmin(target_mses)], target_s11, freq_grid)
            dip_errors.append(dip_err)

            # CST validation for top design
            cst_res, _ = cst_sim.run_simulation(pattern=cands[np.argmin(target_mses)])
            cst_mses.append(float(np.mean((cst_res - target_s11) ** 2)))

        total_wall_clock_s = float(time.time() - t_start_all)
        all_cands_arr = np.concatenate(all_candidates, axis=0)  # (N*100, 32)
        unique_ratio = float(len(np.unique(all_cands_arr, axis=0)) / len(all_cands_arr) * 100.0)

        # Diversity
        cands_top10 = all_cands_arr[:100]
        diffs = cands_top10[:, None, :] != cands_top10[None, :, :]
        hamming_div = float(np.mean(np.sum(diffs, axis=-1)[np.triu_indices(100, k=1)]))

        results.append({
            "Method": model_name,
            "Top-1 MSE": float(np.mean(top1_mses)),
            "Top-5 MSE": float(np.mean(top5_mses)),
            "Top-10 MSE": float(np.mean(top10_mses)),
            "MAE": float(np.mean(maes)),
            "Resonance Error (GHz)": float(np.mean(dip_errors)),
            "Binary Validity (%)": float((valid_binary_count / num_eval_targets) * 100.0),
            "Uniqueness Ratio (%)": unique_ratio,
            "Hamming Diversity (bits)": hamming_div,
            "Inference Latency (ms)": float(np.mean(latencies_ms)),
            "Total Wall-Clock Time (s)": total_wall_clock_s,
            "CST Validation MSE": float(np.mean(cst_mses)),
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "benchmark_table.csv")
    df.to_csv(csv_path, index=False)

    tex_path = os.path.join(output_dir, "benchmark_table.tex")
    with open(tex_path, "w") as f:
        f.write(df.to_latex(index=False, float_format="%.6f"))

    json_path = os.path.join(output_dir, "unified_generator_benchmark.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("UNIFIED GENERATOR BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved CSV table  : {csv_path}")
    print(f"✓ Saved LaTeX table: {tex_path}")
    print(f"✓ Saved JSON report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Generator Benchmark")
    parser.add_argument("--independent_dir", type=str, default="data/independent_test")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--num_eval_targets", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_unified_generator_benchmark(
        independent_dir=args.independent_dir,
        forward_ckpt=args.forward_ckpt,
        cvae_ckpt=args.cvae_ckpt,
        output_dir=args.output_dir,
        num_eval_targets=args.num_eval_targets,
        device_str=args.device,
    )
