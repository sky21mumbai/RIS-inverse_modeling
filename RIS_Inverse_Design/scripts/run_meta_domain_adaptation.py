"""
Meta-Learning Sim2Real Adaptation Evaluation Script.

Evaluates residual meta-adaptation across physical sample budgets N_meas in {0, 1, 5, 10, 20, 50}.
Generates sim2real_learning_curve.png and sim2real_meta_report.json in experiments/results/domain_adaptation/.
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
from domain_adaptation.meta_calibrator import MetaCalibrator
from utils.seed import set_seed


def run_meta_domain_adaptation(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/domain_adaptation",
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    pats = np.load(os.path.join(data_dir, "patterns.npy"))[:150]
    cst_sim = CSTSimulator(mode="mock")
    vna_sim = PhysicalMeasurementSimulator(noise_std=0.02, loss_shift=0.03)

    sim_list, meas_list = [], []
    for pat in pats:
        s, _ = cst_sim.run_simulation(pattern=pat)
        m = vna_sim.simulate_vna_measurement(clean_cst_s11=s, seed=42)
        sim_list.append(s)
        meas_list.append(m)

    sim_arr = np.array(sim_list, dtype=np.float32)
    meas_arr = np.array(meas_list, dtype=np.float32)

    train_sim, test_sim = sim_arr[:100], sim_arr[100:]
    train_meas, test_meas = meas_arr[:100], meas_arr[100:]

    raw_mse = float(np.mean((test_sim - test_meas) ** 2))
    sample_budgets = [0, 1, 5, 10, 20, 50]
    curve_results = []

    print("=" * 60)
    print("RUNNING META-LEARNING SIM2REAL DOMAIN ADAPTATION STUDY")
    print("=" * 60)

    meta_calibrator = MetaCalibrator(device=device)
    meta_calibrator.reptile_meta_train(train_sim, train_meas, outer_steps=15)

    for n in sample_budgets:
        if n == 0:
            cal_mse = raw_mse
            pct_red = 0.0
        else:
            adapted_sim = meta_calibrator.adapt_few_shot(test_sim[:n], test_meas[:n], steps=15)
            with torch.no_grad():
                test_t = torch.from_numpy(test_sim).to(device)
                meta_calibrator.meta_net.eval()
                cal_test = meta_calibrator.meta_net(test_t).cpu().numpy()
            cal_mse = float(np.mean((cal_test - test_meas) ** 2))
            pct_red = float(((raw_mse - cal_mse) / raw_mse) * 100.0)

        curve_results.append({
            "num_vna_samples": n,
            "post_calibration_mse": cal_mse,
            "error_reduction_percentage": pct_red,
        })
        print(f"  N = {n:2d} Samples -> Post-Adaptation MSE: {cal_mse:.6f} ({pct_red:.1f}% Error Reduction)")

    json_path = os.path.join(output_dir, "sim2real_meta_report.json")
    with open(json_path, "w") as f:
        json.dump(curve_results, f, indent=2)

    # -------------------------------------------------------------
    # SIM2REAL LEARNING CURVE PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x_n = [r["num_vna_samples"] for r in curve_results]
    y_mse = [r["post_calibration_mse"] for r in curve_results]

    ax.plot(x_n, y_mse, "g-s", linewidth=2.2, markersize=7, label="MAML / Reptile Meta-Calibrator")
    ax.axhline(raw_mse, color="red", linestyle="--", label=f"Uncalibrated CST Sim ({raw_mse:.6f})")
    ax.set_xlabel("Number of Physical VNA Measurement Samples N", fontsize=11)
    ax.set_ylabel("Test Set Physical Measurement MSE", fontsize=11)
    ax.set_title("Sim2Real Meta-Learning Adaptation Curve", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sim2real_learning_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("META SIM2REAL ADAPTATION STUDY COMPLETED!")
    print(f"✓ Saved meta report  : {json_path}")
    print(f"✓ Saved learning plot: {os.path.join(output_dir, 'sim2real_learning_curve.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Meta Sim2Real Domain Adaptation")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/domain_adaptation")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_meta_domain_adaptation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_str=args.device,
    )
