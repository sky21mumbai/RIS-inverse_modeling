"""
Multi-Objective Pareto Optimization Runner Script.

Extracts non-dominated Pareto front trade-off designs balancing S11 MSE, reflection bandwidth,
fabrication complexity, and structural diversity.
Saves pareto_front_designs.json and pareto_front_plot.png in experiments/results/pareto_optimization/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator
from optimization.pareto import ParetoOptimizer
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_pareto_optimization_script(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/pareto_optimization",
    num_candidates: int = 500,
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
    optimizer = ParetoOptimizer(forward_predictor=forward_predictor, bin_generator=bin_generator)

    # Load target S11
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()

    print("=" * 60)
    print("RUNNING MULTI-OBJECTIVE PARETO OPTIMIZATION")
    print(f"  Candidate Pool Size: {num_candidates}")
    print("=" * 60)

    pareto_list, pareto_topologies = optimizer.find_pareto_front(target_s11, num_candidates=num_candidates)

    json_path = os.path.join(output_dir, "pareto_front_designs.json")
    with open(json_path, "w") as f:
        json.dump(pareto_list, f, indent=2)

    npy_path = os.path.join(output_dir, "pareto_topologies.npy")
    np.save(npy_path, pareto_topologies)

    # -------------------------------------------------------------
    # DIAGNOSTIC PARETO FRONT PLOT (MSE vs Bandwidth vs Complexity)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mses = [item["s11_mse"] for item in pareto_list]
    bws = [item["bandwidth_points"] for item in pareto_list]
    isos = [item["isolated_pixel_count"] for item in pareto_list]

    scatter = ax.scatter(mses, bws, c=isos, cmap="viridis", s=60, edgecolors="black")
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Isolated Pixel Penalty (Complexity)", fontsize=10)

    ax.set_xlabel("S11 Prediction Error (MSE)", fontsize=11)
    ax.set_ylabel("-10 dB Bandwidth Points", fontsize=11)
    ax.set_title("Multi-Objective Pareto Optimal Trade-Off Front", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pareto_front_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("MULTI-OBJECTIVE PARETO OPTIMIZATION COMPLETED SUCCESSFULLY!")
    print(f"✓ Found {len(pareto_list)} non-dominated Pareto optimal RIS designs")
    print(f"✓ Saved Pareto JSON report: {json_path}")
    print(f"✓ Saved Pareto plot       : {os.path.join(output_dir, 'pareto_front_plot.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Objective Pareto Optimization")
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/pareto_optimization")
    parser.add_argument("--num_candidates", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_pareto_optimization_script(
        cvae_ckpt=args.cvae_ckpt,
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_candidates=args.num_candidates,
        device_str=args.device,
    )
