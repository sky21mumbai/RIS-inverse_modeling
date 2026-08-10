"""
Sim2Real Domain Adaptation Evaluation Script.
Evaluates pre-calibration vs post-calibration measurement prediction errors across few-shot VNA samples.
Saves domain_adaptation_report.json and domain_adaptation_plot.png in experiments/results/domain_adaptation/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.run_simulation import CSTSimulator
from hardware_validation.measurements import PhysicalMeasurementSimulator
from domain_adaptation.few_shot import FewShotDomainAdapter
from utils.seed import set_seed


def run_domain_adaptation_evaluation(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/domain_adaptation",
    num_few_shot: int = 20,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    pats = np.load(os.path.join(data_dir, "patterns.npy"))[:100]
    cst_sim = CSTSimulator(mode="mock")
    vna_sim = PhysicalMeasurementSimulator(noise_std=0.02, loss_shift=0.03)

    sim_s11_list, meas_s11_list = [], []
    for pat in pats:
        sim_s11, _ = cst_sim.run_simulation(pattern=pat)
        meas_s11 = vna_sim.simulate_vna_measurement(clean_cst_s11=sim_s11, seed=42)
        sim_s11_list.append(sim_s11)
        meas_s11_list.append(meas_s11)

    sim_arr = np.array(sim_s11_list, dtype=np.float32)
    meas_arr = np.array(meas_s11_list, dtype=np.float32)

    # Split into Few-Shot Training (20) and Test Evaluation (80)
    train_sim, test_sim = sim_arr[:num_few_shot], sim_arr[num_few_shot:]
    train_meas, test_meas = meas_arr[:num_few_shot], meas_arr[num_few_shot:]

    print("=" * 60)
    print(f"RUNNING SIM2REAL DOMAIN ADAPTATION ({num_few_shot} FEW-SHOT VNA SAMPLES)")
    print("=" * 60)

    # 1. Uncalibrated Simulation Error
    raw_sim_mse = float(np.mean((test_sim - test_meas) ** 2))

    # 2. Few-Shot Domain Calibration
    adapter = FewShotDomainAdapter(device=device)
    final_train_loss = adapter.fit(train_sim, train_meas, epochs=50, lr=1e-3)

    calibrated_test_sim = adapter.calibrate(test_sim)
    calibrated_sim_mse = float(np.mean((calibrated_test_sim - test_meas) ** 2))
    error_reduction_pct = float(((raw_sim_mse - calibrated_sim_mse) / raw_sim_mse) * 100.0)

    report_data = {
        "num_few_shot_samples": num_few_shot,
        "raw_uncalibrated_sim_mse": raw_sim_mse,
        "calibrated_post_adaptation_mse": calibrated_sim_mse,
        "error_reduction_percentage": error_reduction_pct,
    }

    json_path = os.path.join(output_dir, "domain_adaptation_report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # -------------------------------------------------------------
    # DIAGNOSTIC ADAPTATION COMPARISON PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(["Uncalibrated CST Sim", "Few-Shot Calibrated"], [raw_sim_mse, calibrated_sim_mse], color=["tab:red", "tab:green"], edgecolor="black", width=0.4)
    ax.set_ylabel("Physical Measurement Error (MSE)", fontsize=11)
    ax.set_title("Sim2Real Domain Adaptation Error Reduction", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)

    for bar, val in zip(bars, [raw_sim_mse, calibrated_sim_mse]):
        ax.text(bar.get_x() + bar.get_width()/2.0, val * 1.05, f"{val:.6f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "domain_adaptation_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("DOMAIN ADAPTATION EVALUATION COMPLETED SUCCESSFULLY!")
    print(f"  Raw Simulation MSE        : {raw_sim_mse:.6f}")
    print(f"  Calibrated Post-Adapt MSE : {calibrated_sim_mse:.6f}")
    print(f"  Sim2Real Error Reduction  : {error_reduction_pct:.1f}%")
    print(f"✓ Saved domain report: {json_path}")
    print(f"✓ Saved domain plot  : {os.path.join(output_dir, 'domain_adaptation_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sim2Real Domain Adaptation Engine")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/domain_adaptation")
    parser.add_argument("--num_few_shot", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_domain_adaptation_evaluation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_few_shot=args.num_few_shot,
        device_str=args.device,
    )
