"""
Autonomous Reinforcement Learning Optimization Script.

Runs PPO closed-loop optimization agent on target S11 spectra, tracks rewards,
and saves rl_optimization_report.json and rl_learning_curve.png in experiments/results/autonomous_design/.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.inference import ForwardPredictor
from autonomous_design.optimizer import ClosedLoopRISOptimizer
from data.cvae_dataset import create_cvae_dataloaders
from utils.seed import set_seed


def run_autonomous_rl(
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/autonomous_design",
    episodes: int = 60,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    optimizer = ClosedLoopRISOptimizer(forward_predictor=forward_predictor, device=device)

    # Load target S11
    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    _, test_conditions = next(iter(test_loader))
    target_s11 = test_conditions[0].numpy()

    print("=" * 60)
    print(f"RUNNING AUTONOMOUS PPO CLOSED-LOOP OPTIMIZATION ({episodes} EPISODES)")
    print("=" * 60)

    top_designs, max_reward = optimizer.optimize_target(target_s11, episodes=episodes, batch_size=32)

    report_data = {
        "episodes": episodes,
        "max_reward_achieved": max_reward,
        "top_design_mse": top_designs[0]["s11_mse"],
        "top_design_reward": top_designs[0]["reward"],
        "top_design_topology": top_designs[0]["pattern"],
    }

    json_path = os.path.join(output_dir, "rl_optimization_report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    # -------------------------------------------------------------
    # LEARNING REWARD DIAGNOSTIC PLOT
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rewards_history = [d["reward"] for d in top_designs]
    ax.plot(range(1, len(rewards_history) + 1), rewards_history, "ro-", linewidth=2, markersize=6)
    ax.set_xlabel("Top Candidate Rank", fontsize=11)
    ax.set_ylabel("Multi-Objective Reward R", fontsize=11)
    ax.set_title("PPO Autonomous RIS Optimization Top Rewards", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rl_learning_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 60)
    print("AUTONOMOUS RL OPTIMIZATION COMPLETED SUCCESSFULLY!")
    print(f"  Max Reward Achieved : {max_reward:.4f}")
    print(f"  Top Design MSE      : {top_designs[0]['s11_mse']:.6f}")
    print(f"✓ Saved RL report JSON: {json_path}")
    print(f"✓ Saved RL plot       : {os.path.join(output_dir, 'rl_learning_curve.png')}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous RL Optimization")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/autonomous_design")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_autonomous_rl(
        forward_ckpt=args.forward_ckpt,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        episodes=args.episodes,
        device_str=args.device,
    )
