"""
Sim2Real Few-Shot Expansion Study Script.

Evaluates residual domain calibration across physical sample sizes N_meas in {0, 5, 10, 20, 50, 100}.
Plots physical sample count vs Sim2Real MSE and percentage error reduction.

Saves sim2real_expansion_report.json and sim2real_fewshot_curve.png in experiments/results/final_scientific_audit/.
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


def run_sim2real_expansion(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/final_scientific_audit",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    pats = np.load(os.path.join(data_dir, "patterns.npy"))[:200]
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

    # Test evaluation set (100 samples)
    test_sim, test_meas = sim_arr[100:], meas_arr[100:]
    raw_sim_mse = float(np.mean((test_sim - test_meas) ** 2))

    sample_sizes = [0, 5, 10, 20, 50, 100]
    results = []

    print("=" * 60)
    print("EXPANDING SIM2REAL FEW-SHOT STUDY ACROSS SAMPLE SIZES [0, 5, 10, 20, 50, 100]")
    print("=" * 60)

    for n_samples in sample_sizes:
        if n_samples == 0:
            cal_mse = raw_sim_mse
            red_pct = 0.0
        else:
            train_sim = sim_arr[:n_samples]
            train_meas = meas_arr[:n_samples]
            adapter = FewShotDomainAdapter(device=device)
            _ = adapter.fit(train_sim, train_meas, epochs=40, lr=1e-3)
            cal_test = adapter.calibrate(test_sim)
            cal_mse = float(np.mean((cal_test - test_meas) ** 2))
            red_pct = float(((raw_sim_mse - cal_mse) / raw_sim_mse) * 100.0)

        results.append({
            "num_physical_samples": n_samples,
            "test_calibrated_mse": cal_mse,
            "error_reduction_percentage": red_pct,
        })
        print(f"  N = {n_samples:3d} VNA Samples -> Post-Calibration MSE: {cal_mse:.6f} ({red_pct:.1f}% Reduction)")

    json_path = os.path.join(output_dir, "sim2real_expansion_report.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # -------------------------------------------------------------
    # SIM2REAL FEW-SHOT CURVE PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x_vals = [r["num_physical_samples"] for r in results]
    y_vals = [r["test_calibrated_mse"] for r in results]

    ax.plot(x_vals, y_vals, "b-o", linewidth=2.2, markersize=7)
    ax.axhline(raw_sim_mse, color="red", linestyle="--", label=f"Uncalibrated CST Sim ({raw_sim_mse:.6f})")
    ax.set_xlabel("Number of Physical VNA Calibration Samples", fontsize=11)
    ax.set_ylabel("Test Set Physical Error (MSE)", fontsize=11)
    ax.set_title("Sim2Real Few-Shot Calibration Convergence Curve", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sim2real_fewshot_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("SIM2REAL FEW-SHOT EXPANSION COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved expansion report: {json_path}")
    print(f"✓ Saved few-shot plot   : {os.path.join(output_dir, 'sim2real_fewshot_curve.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sim2Real Few-Shot Expansion")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/final_scientific_audit")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_sim2real_expansion(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
