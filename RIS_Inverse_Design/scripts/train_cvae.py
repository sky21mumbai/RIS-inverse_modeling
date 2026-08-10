"""
Train Conditional Variational Autoencoder (CVAE) Script.
Executes joint training of CVAE encoder and decoder, logs loss and KL divergence to TensorBoard,
and saves best model checkpoint to experiments/checkpoints/cvae/best_cvae.pt.
"""

import os
import sys
import json
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cvae_dataset import create_cvae_dataloaders
from models.cvae.cvae import RIS_CVAE
from models.cvae.train import CVAETrainer
from utils.seed import set_seed


def plot_cvae_training_curves(history: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    epochs = history["epoch"]

    # 1. Total Loss Curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_loss"], "b-", label="Train CVAE Loss", linewidth=1.8)
    ax.plot(epochs, history["val_loss"], "r-", label="Val CVAE Loss", linewidth=1.8)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("CVAE Loss", fontsize=11)
    ax.set_title("CVAE Training and Validation Loss Curves", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cvae_training_loss.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. KL Divergence Curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_kl"], "m-", label="Train KL Divergence", linewidth=1.8)
    ax.plot(epochs, history["val_kl"], "c-", label="Val KL Divergence", linewidth=1.8)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("KL Divergence (KLD)", fontsize=11)
    ax.set_title("CVAE Gaussian Latent Space KL Divergence Curve", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "kl_divergence_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✓ Saved cvae_training_loss.png and kl_divergence_curve.png to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Train RIS-CVAE Generative Model.")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--beta", type=float, default=0.001, help="KL divergence weight beta.")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    if not os.path.exists(os.path.join(args.data_dir, "patterns.npy")):
        os.system(f"{sys.executable} scripts/prepare_dataset.py --num_samples 10000 --output_dir {args.data_dir}")

    dataloaders = create_cvae_dataloaders(data_dir=args.data_dir, batch_size=args.batch_size, seed=args.seed)

    config = {
        "training": {
            "learning_rate": args.lr,
            "weight_decay": 1e-5,
            "beta": args.beta,
            "scheduler_patience": 15,
            "early_stop_patience": 30,
        },
        "checkpoint": {"save_dir": "experiments/checkpoints/cvae"},
        "logging": {"log_dir": "experiments/logs/cvae"},
    }

    cvae = RIS_CVAE(pattern_dim=32, s11_dim=402, latent_dim=64, decoder_output_dim=1024)
    trainer = CVAETrainer(model=cvae, config=config, device=device)

    print("=" * 60)
    print(f"STARTING CVAE TRAINING ({args.epochs} EPOCHS, BETA = {args.beta})")
    print("=" * 60)

    history = trainer.train(
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        epochs=args.epochs,
        checkpoint_filename="best_cvae.pt",
        verbose=True,
    )

    results_dir = "experiments/results/cvae_results"
    plot_cvae_training_curves(history, results_dir)

    print("=" * 60)
    print("CVAE TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Best checkpoint saved to: experiments/checkpoints/cvae/best_cvae.pt")
    print("=" * 60)


if __name__ == "__main__":
    main()
