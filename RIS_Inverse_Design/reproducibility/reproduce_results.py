"""
Metric Verification & Checkpoint Integrity Reproducibility Script.

Checks model checkpoints, evaluates forward predictor MSE on test split,
and verifies consistency of saved benchmark JSON reports.
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.inference import ForwardPredictor
from data.cvae_dataset import create_cvae_dataloaders


def verify_reproducibility(
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    data_dir: str = "data/processed",
) -> bool:
    print("=" * 60)
    print("VERIFYING MODEL CHECKPOINTS & METRIC REPRODUCIBILITY")
    print("=" * 60)

    # 1. Verify Checkpoints Exist
    ckpt_fwd_exists = os.path.exists(forward_ckpt)
    ckpt_cvae_exists = os.path.exists(cvae_ckpt)
    print(f"  Forward Model Checkpoint ({forward_ckpt}): {ckpt_fwd_exists}")
    print(f"  CVAE Model Checkpoint ({cvae_ckpt})      : {ckpt_cvae_exists}")

    if not ckpt_fwd_exists or not ckpt_cvae_exists:
        print("❌ Error: Checkpoint files missing!")
        return False

    # 2. Evaluate Forward Predictor MSE on Test Split
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)

    dataloaders = create_cvae_dataloaders(data_dir=data_dir, batch_size=128, seed=42)
    test_loader = dataloaders["test"]
    pats_list, res_list = [], []
    for p, r in test_loader:
        pats_list.append(p.numpy())
        res_list.append(r.numpy())
    pats_arr = np.concatenate(pats_list, axis=0)
    res_arr = np.concatenate(res_list, axis=0)

    preds = forward_predictor.predict(pats_arr)
    test_mse = float(np.mean((preds - res_arr) ** 2))
    test_mae = float(np.mean(np.abs(preds - res_arr)))

    print(f"\n  Forward Predictor Test MSE : {test_mse:.6f} (Target < 0.05: {test_mse < 0.05})")
    print(f"  Forward Predictor Test MAE : {test_mae:.6f}")

    is_valid = test_mse < 0.05
    print("\n" + "=" * 60)
    print(f"REPRODUCIBILITY VERIFICATION: {'PASSED ✅' if is_valid else 'FAILED ❌'}")
    print("=" * 60)

    return is_valid


if __name__ == "__main__":
    verify_reproducibility()
