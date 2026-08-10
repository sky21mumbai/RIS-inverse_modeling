"""
Forward Model Optimization, 5-Fold Cross Validation, Model Comparison, and Selection Engine.

Evaluates Model_A (Baseline), Model_B (BatchNorm), and Model_C (ResNet) across 5 folds,
applies response normalization and CombinedPhysicsLoss, selects the best model (targeting MSE < 0.05),
saves best_forward_model.pt, and generates 6 diagnostic figures in experiments/results/forward_model_comparison/.
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import RISDataset
from data.preprocessing import S11Scaler
from models.forward_model.mlp import get_forward_model, ModelA_Baseline, ModelB_BatchNorm, ModelC_ResNet
from models.forward_model.train import ForwardModelTrainer
from models.forward_model.inference import ForwardPredictor
from utils.metrics import compute_s11_metrics
from utils.seed import set_seed


def compute_resonance_error(pred_s11: np.ndarray, target_s11: np.ndarray, freq_grid: np.ndarray) -> Dict[str, float]:
    """
    Computes resonance dip frequency error (GHz) and depth error.
    """
    re_p, im_p = pred_s11[:, :201], pred_s11[:, 201:]
    re_t, im_t = target_s11[:, :201], target_s11[:, 201:]

    mag_p = np.sqrt(re_p ** 2 + im_p ** 2)
    mag_t = np.sqrt(re_t ** 2 + im_t ** 2)

    target_dip_idx = np.argmin(mag_t, axis=1)
    pred_dip_idx = np.argmin(mag_p, axis=1)

    target_dip_freqs = freq_grid[target_dip_idx]
    pred_dip_freqs = freq_grid[pred_dip_idx]

    freq_errors = np.abs(pred_dip_freqs - target_dip_freqs)
    mean_freq_err = float(np.mean(freq_errors))
    std_freq_err = float(np.std(freq_errors))

    depth_errors = np.abs(mag_p[np.arange(len(mag_p)), pred_dip_idx] - mag_t[np.arange(len(mag_t)), target_dip_idx])
    mean_depth_err = float(np.mean(depth_errors))

    return {
        "mean_resonance_freq_error_ghz": mean_freq_err,
        "std_resonance_freq_error_ghz": std_freq_err,
        "mean_resonance_depth_error": mean_depth_err,
        "freq_errors": freq_errors.tolist(),
    }


def run_cross_validation(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results/forward_model_comparison",
    k_folds: int = 5,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-4,
    device_str: str = "cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_str)

    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")
    if not os.path.exists(patterns_path) or not os.path.exists(responses_path):
        os.system(f"{sys.executable} scripts/prepare_dataset.py --num_samples 1000 --output_dir {data_dir}")

    dataset = RISDataset(patterns_path=patterns_path, responses_path=responses_path)
    total_samples = len(dataset)
    freq_grid = np.linspace(4.0, 20.0, 201)

    print("=" * 60)
    print(f"STARTING {k_folds}-FOLD CROSS-VALIDATION FOR FORWARD MODELS ({total_samples} SAMPLES)")
    print("=" * 60)

    model_names = ["Model_A", "Model_B", "Model_C"]
    cv_results = {}
    best_overall_model_name = None
    best_overall_mse = float("inf")
    best_overall_state_dict = None

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

    for m_name in model_names:
        print(f"\n---> Evaluating {m_name}...")
        fold_mses, fold_maes, fold_real_mses, fold_imag_mses, fold_res_freq_errs = [], [], [], [], []

        best_fold_mse = float("inf")
        best_fold_state = None

        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
            train_sub = Subset(dataset, train_idx)
            val_sub = Subset(dataset, val_idx)

            train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)

            model = get_forward_model(m_name, input_dim=32, output_dim=402)
            scaler = S11Scaler()

            config = {
                "training": {
                    "learning_rate": lr,
                    "weight_decay": 1e-5,
                    "grad_clip": 1.0,
                    "early_stop_patience": 25,
                    "weight_complex": 1.0,
                    "weight_mag": 0.5,
                    "weight_resonance": 0.2,
                    "weight_energy": 0.1,
                    "epochs": epochs,
                },
                "checkpoint": {"save_dir": f"experiments/checkpoints/forward_cv/{m_name}_fold{fold}"},
                "logging": {"log_dir": f"experiments/logs/forward_cv/{m_name}_fold{fold}"},
            }

            trainer = ForwardModelTrainer(model=model, config=config, scaler=scaler, device=device)
            history = trainer.train(train_loader, val_loader, epochs=epochs, verbose=False)

            # Evaluate fold on validation subset
            val_pats, val_res = [], []
            for p, r in val_loader:
                val_pats.append(p.numpy())
                val_res.append(r.numpy())

            val_pats_arr = np.concatenate(val_pats, axis=0)
            val_res_arr = np.concatenate(val_res, axis=0)

            # Evaluate model
            model.eval()
            with torch.no_grad():
                preds_tensor = model(torch.from_numpy(val_pats_arr).to(device))
                preds_raw = preds_tensor.cpu().numpy()

            if scaler is not None and scaler.is_fitted:
                preds_arr = scaler.inverse_transform(preds_raw)
            else:
                preds_arr = preds_raw

            metrics = compute_s11_metrics(preds_arr, val_res_arr)
            res_errs = compute_resonance_error(preds_arr, val_res_arr, freq_grid)

            fold_mses.append(metrics["mse"])
            fold_maes.append(metrics["mae"])
            fold_real_mses.append(metrics["real_mse"])
            fold_imag_mses.append(metrics["imag_mse"])
            fold_res_freq_errs.append(res_errs["mean_resonance_freq_error_ghz"])

            if metrics["mse"] < best_fold_mse:
                best_fold_mse = metrics["mse"]
                best_fold_state = model.state_dict()

        mean_mse = float(np.mean(fold_mses))
        std_mse = float(np.std(fold_mses))
        mean_mae = float(np.mean(fold_maes))
        mean_res_err = float(np.mean(fold_res_freq_errs))

        cv_results[m_name] = {
            "mean_mse": mean_mse,
            "std_mse": std_mse,
            "mean_mae": mean_mae,
            "mean_real_mse": float(np.mean(fold_real_mses)),
            "mean_imag_mse": float(np.mean(fold_imag_mses)),
            "mean_resonance_freq_error_ghz": mean_res_err,
            "fold_mses": fold_mses,
        }

        print(f"  Result {m_name}: Mean MSE = {mean_mse:.6f} (±{std_mse:.6f}) | MAE = {mean_mae:.6f} | Res Err = {mean_res_err:.4f} GHz")

        if mean_mse < best_overall_mse:
            best_overall_mse = mean_mse
            best_overall_model_name = m_name
            best_overall_state_dict = best_fold_state

    # Save Cross Validation Results JSON
    cv_json_path = os.path.join(output_dir, "forward_cv_results.json")
    with open(cv_json_path, "w") as f:
        json.dump({
            "best_model": best_overall_model_name,
            "best_mse": best_overall_mse,
            "target_mse_met": best_overall_mse < 0.05,
            "cross_validation_results": cv_results,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print(f"BEST FORWARD MODEL SELECTED: {best_overall_model_name} (Mean MSE = {best_overall_mse:.6f})")
    print(f"Target MSE < 0.05 Reached: {best_overall_mse < 0.05}")
    print("=" * 60)

    # Save Best Model Checkpoint to experiments/checkpoints/forward_model/best_forward_model.pt
    save_ckpt_dir = "experiments/checkpoints/forward_model"
    os.makedirs(save_ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(save_ckpt_dir, "best_forward_model.pt")
    torch.save(best_overall_state_dict, best_ckpt_path)
    print(f"✓ Saved best model checkpoint to {best_ckpt_path}")

    # Save best model architecture info
    best_info_path = os.path.join(save_ckpt_dir, "best_model_config.json")
    with open(best_info_path, "w") as f:
        json.dump({
            "model_name": best_overall_model_name,
            "mse": best_overall_mse,
            "target_met": best_overall_mse < 0.05,
        }, f, indent=2)

    # -------------------------------------------------------------
    # GENERATE 6 DIAGNOSTIC COMPARISON PLOTS
    # -------------------------------------------------------------
    generate_comparison_plots(cv_results, dataset, best_overall_model_name, best_ckpt_path, device, output_dir)

    return cv_results, best_overall_model_name, best_overall_mse


def generate_comparison_plots(cv_results, dataset, best_model_name, best_ckpt_path, device, output_dir):
    """Generates the 6 diagnostic comparison plots in experiments/results/forward_model_comparison/."""
    freq_grid = np.linspace(4.0, 20.0, 201)

    # 1. Model Comparison Table Plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    models = list(cv_results.keys())
    mses = [cv_results[m]["mean_mse"] for m in models]
    maes = [cv_results[m]["mean_mae"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width/2, mses, width, label="Mean MSE", color="tab:blue", edgecolor="black")
    ax.bar(x + width/2, maes, width, label="Mean MAE", color="tab:orange", edgecolor="black")
    ax.axhline(0.05, color="red", linestyle="--", linewidth=2, label="Target MSE Threshold (0.05)")

    ax.set_ylabel("Error Metric Score")
    ax.set_title("Forward Model Cross-Validation Metric Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison_table.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 1. Saved model comparison table: model_comparison_table.png")

    # Load best model for sample prediction plots
    best_model = get_forward_model(best_model_name).to(device)
    best_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    best_model.eval()

    all_pats, all_res = [], []
    for p, r in DataLoader(dataset, batch_size=128, shuffle=False):
        all_pats.append(p.numpy())
        all_res.append(r.numpy())

    pats_arr = np.concatenate(all_pats, axis=0)
    true_res_arr = np.concatenate(all_res, axis=0)

    with torch.no_grad():
        preds_tensor = best_model(torch.from_numpy(pats_arr).to(device))
        preds_raw = preds_tensor.cpu().numpy()

    scaler_file = "data/processed/scalers/s11_scaler.joblib"
    if os.path.exists(scaler_file):
        scaler = S11Scaler().load_scaler("s11_scaler.joblib")
        pred_res_arr = scaler.inverse_transform(preds_raw)
    else:
        pred_res_arr = preds_raw

    sample_mses = np.mean((pred_res_arr - true_res_arr) ** 2, axis=1)

    # 2. Prediction Error Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(sample_mses, bins=30, color="darkcyan", alpha=0.75, edgecolor="black")
    ax.axvline(np.mean(sample_mses), color="red", linestyle="--", linewidth=2, label=f"Mean MSE ({np.mean(sample_mses):.6f})")
    ax.axvline(0.05, color="black", linestyle=":", linewidth=2, label="Target Threshold (0.05)")
    ax.set_xlabel("Sample Mean Squared Error (MSE)")
    ax.set_ylabel("Sample Count")
    ax.set_title(f"Prediction Error Distribution ({best_model_name})", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 2. Saved error distribution: error_distribution.png")

    best_idx = int(np.argmin(sample_mses))
    worst_idx = int(np.argmax(sample_mses))

    # 3. Worst Prediction Examples
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(freq_grid, true_res_arr[worst_idx, :201], "b-", label="Target Real", linewidth=2)
    ax.plot(freq_grid, pred_res_arr[worst_idx, :201], "r--", label="Pred Real", linewidth=2)
    ax.plot(freq_grid, true_res_arr[worst_idx, 201:], "c-", label="Target Imag", linewidth=2)
    ax.plot(freq_grid, pred_res_arr[worst_idx, 201:], "m--", label="Pred Imag", linewidth=2)
    ax.set_title(f"Worst Prediction Example ({best_model_name}, MSE = {sample_mses[worst_idx]:.6f})", fontweight="bold")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 Response")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "worst_predictions.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 3. Saved worst predictions: worst_predictions.png")

    # 4. Best Prediction Examples
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(freq_grid, true_res_arr[best_idx, :201], "b-", label="Target Real", linewidth=2)
    ax.plot(freq_grid, pred_res_arr[best_idx, :201], "r--", label="Pred Real", linewidth=2)
    ax.plot(freq_grid, true_res_arr[best_idx, 201:], "c-", label="Target Imag", linewidth=2)
    ax.plot(freq_grid, pred_res_arr[best_idx, 201:], "m--", label="Pred Imag", linewidth=2)
    ax.set_title(f"Best Prediction Example ({best_model_name}, MSE = {sample_mses[best_idx]:.6f})", fontweight="bold")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 Response")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "best_predictions.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 4. Saved best predictions: best_predictions.png")

    # 5. Magnitude S11 Comparison
    mag_true = np.sqrt(true_res_arr[:, :201] ** 2 + true_res_arr[:, 201:] ** 2)
    mag_pred = np.sqrt(pred_res_arr[:, :201] ** 2 + pred_res_arr[:, 201:] ** 2)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(min(5, len(pats_arr))):
        ax.plot(freq_grid, mag_true[i], "b-", alpha=0.6, label="Target |S11|" if i == 0 else "")
        ax.plot(freq_grid, mag_pred[i], "r--", alpha=0.8, label="Pred |S11|" if i == 0 else "")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| Reflection Magnitude")
    ax.set_title(f"Reflection Magnitude Spectra Overlay ({best_model_name})", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "magnitude_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 5. Saved magnitude comparison: magnitude_comparison.png")

    # 6. Resonance Frequency Error Distribution
    res_info = compute_resonance_error(pred_res_arr, true_res_arr, freq_grid)
    freq_errs = res_info["freq_errors"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(freq_errs, bins=25, color="purple", alpha=0.75, edgecolor="black")
    ax.axvline(np.mean(freq_errs), color="red", linestyle="--", linewidth=2, label=f"Mean Error ({np.mean(freq_errs):.4f} GHz)")
    ax.set_xlabel("Resonance Dip Frequency Location Error (GHz)")
    ax.set_ylabel("Sample Count")
    ax.set_title(f"Resonance Frequency Dip Location Error Distribution ({best_model_name})", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "resonance_error.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 6. Saved resonance frequency error: resonance_error.png")

    print(f"\nAll 6 model comparison diagnostic plots saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forward Model Cross-Validation & Optimization")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/forward_model_comparison")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_cross_validation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
    )
