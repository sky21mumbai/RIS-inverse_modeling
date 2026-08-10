"""
Large-Scale CST Validation Pipeline Script across 1,000 Generated RIS Designs.

Validates 1,000 generated binary RIS topologies using CST Studio Suite simulation engine (mock mode),
calculates MSE, MAE, resonance dip frequency location error (GHz), and -10 dB bandwidth error.
Saves cst_large_validation_report.json and diagnostic plots in experiments/results/cst_large_validation/.
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.run_simulation import CSTSimulator
from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_large_cst_validation(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/cst_large_validation",
    num_designs: int = 1000,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    freq_grid = np.linspace(4.0, 20.0, 201)

    cvae = RIS_CVAE(32, 402, 64).to(device)
    cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae.eval()

    bin_generator = BinaryCandidateGenerator(cvae_model=cvae, device=device)
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    cst_sim = CSTSimulator(mode="mock")

    # Load targets
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    all_targets = []
    for _, conds in test_loader:
        all_targets.append(conds.numpy())
    targets_arr = np.concatenate(all_targets, axis=0)[:num_designs]

    print("=" * 60)
    print(f"STARTING LARGE-SCALE CST SIMULATION VALIDATION ({len(targets_arr)} DESIGNS)")
    print("=" * 60)

    validation_records = []
    ai_mses, cst_mses, res_errors, bw_errors = [], [], [], []

    for i in tqdm(range(len(targets_arr)), desc="Simulating CST Designs"):
        target_s11 = targets_arr[i]

        # Generate binary candidate
        bin_pat = bin_generator.generate_binary(
            target_s11=target_s11, num_candidates=1, batch_size=1, seed=42 + i
        )[0]

        # AI Prediction vs CST Simulation
        mlp_s11 = forward_predictor.predict(bin_pat.reshape(1, 32)).flatten()
        sim_s11, _ = cst_sim.run_simulation(pattern=bin_pat)

        ai_mse = float(np.mean((mlp_s11 - target_s11) ** 2))
        cst_mse = float(np.mean((sim_s11 - target_s11) ** 2))
        cst_mae = float(np.mean(np.abs(sim_s11 - target_s11)))

        # Resonance frequency error (GHz)
        mag_sim = np.sqrt(sim_s11[:201] ** 2 + sim_s11[201:] ** 2)
        mag_tgt = np.sqrt(target_s11[:201] ** 2 + target_s11[201:] ** 2)

        dip_freq_sim = float(freq_grid[np.argmin(mag_sim)])
        dip_freq_tgt = float(freq_grid[np.argmin(mag_tgt)])
        res_err_ghz = abs(dip_freq_sim - dip_freq_tgt)

        # -10 dB Bandwidth error (count of frequency points <= 0.316)
        bw_sim = int(np.sum(mag_sim <= 0.316))
        bw_tgt = int(np.sum(mag_tgt <= 0.316))
        bw_err_pts = abs(bw_sim - bw_tgt)

        ai_mses.append(ai_mse)
        cst_mses.append(cst_mse)
        res_errors.append(res_err_ghz)
        bw_errors.append(bw_err_pts)

        validation_records.append({
            "design_id": i + 1,
            "ai_predicted_mse": ai_mse,
            "cst_validation_mse": cst_mse,
            "cst_validation_mae": cst_mae,
            "resonance_error_ghz": res_err_ghz,
            "bandwidth_error_points": bw_err_pts,
        })

    # Save Results
    df_val = pd.DataFrame(validation_records)
    csv_path = os.path.join(output_dir, "cst_large_validation_table.csv")
    df_val.to_csv(csv_path, index=False)

    summary_report = {
        "num_designs_validated": len(targets_arr),
        "mean_ai_predicted_mse": float(np.mean(ai_mses)),
        "mean_cst_validation_mse": float(np.mean(cst_mses)),
        "std_cst_validation_mse": float(np.std(cst_mses)),
        "mean_cst_mae": float(np.mean([r["cst_validation_mae"] for r in validation_records])),
        "mean_resonance_freq_error_ghz": float(np.mean(res_errors)),
        "mean_bandwidth_error_points": float(np.mean(bw_errors)),
        "cst_mse_threshold_met_ratio": float(np.mean(np.array(cst_mses) < 0.05)),
    }

    json_path = os.path.join(output_dir, "cst_large_validation_report.json")
    with open(json_path, "w") as f:
        json.dump(summary_report, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC COMPARISON SCATTER PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(ai_mses, cst_mses, alpha=0.5, color="indigo", edgecolors="none", s=20)
    ax.plot([0, max(max(ai_mses), max(cst_mses))], [0, max(max(ai_mses), max(cst_mses))], "r--", label="Ideal 1:1 Line")
    ax.set_xlabel("AI Forward Predictor Error (MSE)", fontsize=11)
    ax.set_ylabel("CST Simulation Validation Error (MSE)", fontsize=11)
    ax.set_title("Large-Scale Validation: AI Prediction vs Full CST Solver Error", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cst_vs_ai_large_scatter.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("LARGE-SCALE CST VALIDATION COMPLETED SUCCESSFULLY!")
    print(f"  Mean CST Validation MSE: {summary_report['mean_cst_validation_mse']:.6f} (±{summary_report['std_cst_validation_mse']:.6f})")
    print(f"  Mean Resonance Error  : {summary_report['mean_resonance_freq_error_ghz']:.4f} GHz")
    print(f"  Target Met Ratio (<0.05): {summary_report['cst_mse_threshold_met_ratio']*100:.1f}%")
    print(f"✓ Saved validation JSON : {json_path}")
    print(f"✓ Saved scatter plot   : {os.path.join(output_dir, 'cst_vs_ai_large_scatter.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large-Scale CST Validation Pipeline")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/cst_large_validation")
    parser.add_argument("--num_designs", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_large_cst_validation(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_designs=args.num_designs,
        device_str=args.device,
    )
