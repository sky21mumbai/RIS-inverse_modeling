"""
Train Forward Prediction Model Script.
Executes training loop, records training/validation loss curves for Real and Imaginary S11 parts,
and evaluates performance metrics on the test dataset split.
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

from data.dataloader import create_dataloaders
from models.forward_model.mlp import ForwardMLP
from models.forward_model.train import ForwardModelTrainer
from models.forward_model.inference import ForwardPredictor
from utils.metrics import compute_s11_metrics
from utils.seed import set_seed


def plot_paper_fig2_loss_curves(history: dict, save_path: str):
    """
    Plots the training and validation loss curves of the forward prediction model,
    reproducing Fig. 2 of Zhao et al. (IEEE IWS 2024).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = history["epoch"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, history.get("train_complex", history["train_loss"]), "r-", label="Training Complex Loss", linewidth=1.5)
    ax.plot(epochs, history.get("val_complex", history["val_loss"]), "r:", label="Validation Complex Loss", linewidth=1.5)
    ax.plot(epochs, history["train_loss"], "b-", label="Training Total Loss", linewidth=1.5)
    ax.plot(epochs, history["val_loss"], "b:", label="Validation Total Loss", linewidth=1.5)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (MSE)", fontsize=11)
    ax.set_title("Forward Prediction Model Loss Curves (Paper Fig. 2 Reproduction)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved paper-style loss curves to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Forward Prediction Model.")
    parser.add_argument("--config", type=str, default="configs/forward_model.yaml", help="Config file path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu).")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr:
        config.setdefault("training", {})["learning_rate"] = args.lr

    device_str = args.device or config.get("experiment", {}).get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)

    data_dir = config.get("data", {}).get("data_dir", "data/processed")
    if not os.path.exists(os.path.join(data_dir, "patterns.npy")):
        print(f"Dataset not found in {data_dir}. Generating synthetic dataset...")
        os.system(f"{sys.executable} scripts/prepare_dataset.py --num_samples 1000 --output_dir {data_dir}")

    batch_size = config.get("training", {}).get("batch_size", 128)
    dataloaders = create_dataloaders(data_dir=data_dir, batch_size=batch_size, seed=seed)

    input_dim = config.get("model", {}).get("input_dim", 32)
    output_dim = config.get("model", {}).get("output_dim", 402)
    dropout = config.get("model", {}).get("dropout", 0.0)

    model = ForwardMLP(input_dim=input_dim, output_dim=output_dim, dropout=dropout)
    trainer = ForwardModelTrainer(model=model, config=config, device=device)

    epochs = config.get("training", {}).get("epochs", 500)
    print("=" * 60)
    print(f"FORWARD prediction model training ({epochs} epochs, device: {device})")
    print("=" * 60)

    history = trainer.train(train_loader=dataloaders["train"], val_loader=dataloaders["val"], epochs=epochs)

    # Save paper Fig. 2 reproduction plot
    results_dir = "experiments/results/forward_model_results"
    os.makedirs(results_dir, exist_ok=True)
    loss_curve_path = os.path.join(results_dir, "loss_curves.png")
    plot_paper_fig2_loss_curves(history, loss_curve_path)

    # Evaluate on Test DataLoader Split
    print("\nEvaluating trained model on Test Split...")
    best_ckpt = os.path.join(trainer.save_dir, "best_forward_model.pt")
    predictor = ForwardPredictor(checkpoint_path=best_ckpt, device=device)

    test_patterns, test_responses = [], []
    for pats, res in dataloaders["test"]:
        test_patterns.append(pats.numpy())
        test_responses.append(res.numpy())

    test_pats_arr = np.concatenate(test_patterns, axis=0)
    test_res_arr = np.concatenate(test_responses, axis=0)

    preds_arr = predictor.predict(test_pats_arr)
    test_metrics = compute_s11_metrics(preds_arr, test_res_arr)

    metrics_path = os.path.join(results_dir, "forward_test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)

    print("=" * 60)
    print("FORWARD PREDICTOR TEST EVALUATION METRICS")
    print(f"  Total MSE Loss : {test_metrics['mse']:.6f}")
    print(f"  Total MAE Error: {test_metrics['mae']:.6f}")
    print(f"  Real Part MSE  : {test_metrics['real_mse']:.6f}")
    print(f"  Imag Part MSE  : {test_metrics['imag_mse']:.6f}")
    print(f"  Max Absolute Err: {test_metrics['max_error']:.6f}")
    print(f"✓ Saved test metrics to {metrics_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
