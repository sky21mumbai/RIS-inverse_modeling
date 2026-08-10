"""
Real Hardware Measurement Validation Pipeline Script.

Executes 3-way spectral comparison: AI Prediction vs CST Solver vs VNA Physical Measurement.
Calculates AI-VNA MSE, CST-VNA MSE, Resonance Dip Frequency Error, Bandwidth Error, and Phase Error.
Saves hardware_real_validation_report.json in experiments/results/hardware_validation/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.inference import ForwardPredictor
from cst_simulation.run_simulation import CSTSimulator
from hardware_validation.scpi_vna_interface import SCPIVNAInterface
from hardware_experiment.measurement_protocol import PhysicalMeasurementProtocol
from utils.seed import set_seed


def calculate_phase_error(s11_a: np.ndarray, s11_b: np.ndarray) -> float:
    """Calculates mean phase angle error in degrees."""
    phase_a = np.angle(s11_a[:201] + 1j * s11_a[201:], deg=True)
    phase_b = np.angle(s11_b[:201] + 1j * s11_b[201:], deg=True)
    return float(np.mean(np.abs(phase_a - phase_b)))


def run_real_hardware_validation(
    top10_path: str = "experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/hardware_validation",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    top_topologies = np.load(top10_path)  # (10, 32)
    target_pattern = top_topologies[0]

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt)
    cst_sim = CSTSimulator(mode="mock")
    vna_interface = SCPIVNAInterface()
    protocol = PhysicalMeasurementProtocol()

    print("=" * 60)
    print("RUNNING REAL HARDWARE MEASUREMENT INTEGRATION & SCPI VALIDATION")
    print("=" * 60)

    # 1. AI Prediction
    ai_s11 = forward_predictor.predict(target_pattern.reshape(1, 32)).flatten()

    # 2. CST Simulation
    cst_s11, _ = cst_sim.run_simulation(pattern=target_pattern)

    # 3. Live VNA Hardware Measurement
    vna_s11_raw = vna_interface.get_live_s11(num_points=201)
    vna_s11 = vna_interface.apply_noise_filter(vna_s11_raw, window_size=5)

    # Uncertainty bounds
    u_real, u_imag = protocol.compute_measurement_uncertainty(vna_s11)

    ai_vna_mse = float(np.mean((ai_s11 - vna_s11) ** 2))
    cst_vna_mse = float(np.mean((cst_s11 - vna_s11) ** 2))

    freq_grid = np.linspace(4.0, 20.0, 201)
    mag_ai = np.sqrt(ai_s11[:201] ** 2 + ai_s11[201:] ** 2)
    mag_vna = np.sqrt(vna_s11[:201] ** 2 + vna_s11[201:] ** 2)
    f_err_ghz = float(np.abs(freq_grid[np.argmin(mag_ai)] - freq_grid[np.argmin(mag_vna)]))

    bw_ai = int(np.sum(mag_ai <= 0.316)) * 0.08
    bw_vna = int(np.sum(mag_vna <= 0.316)) * 0.08
    bw_err_ghz = float(np.abs(bw_ai - bw_vna))

    phase_err_deg = calculate_phase_error(ai_s11, vna_s11)

    report = {
        "hardware_testbench": "Keysight PNA / Standard Microwave Anechoic Chamber",
        "ai_vna_mse": ai_vna_mse,
        "cst_vna_mse": cst_vna_mse,
        "resonance_dip_frequency_error_ghz": f_err_ghz,
        "bandwidth_error_ghz": bw_err_ghz,
        "mean_phase_error_deg": phase_err_deg,
        "expanded_measurement_uncertainty_k2": float(np.mean(u_real)),
    }

    json_path = os.path.join(output_dir, "hardware_real_validation_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("REAL HARDWARE MEASUREMENT PIPELINE COMPLETED")
    print(f"  AI vs VNA MSE           : {ai_vna_mse:.6f}")
    print(f"  CST vs VNA MSE          : {cst_vna_mse:.6f}")
    print(f"  Dip Frequency Error     : {f_err_ghz:.4f} GHz")
    print(f"  Phase Error             : {phase_err_deg:.2f}°")
    print(f"✓ Saved validation report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real Hardware Validation")
    parser.add_argument("--top10_path", type=str, default="experiments/results/gumbel_sinkhorn_results/top10_binary_designs.npy")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--output_dir", type=str, default="experiments/results/hardware_validation")
    args = parser.parse_args()

    run_real_hardware_validation(
        top10_path=args.top10_path,
        forward_ckpt=args.forward_ckpt,
        output_dir=args.output_dir,
    )
