"""
Experiment Management and System Metadata Tracker Script.
Captures seed, dataset version, model configuration, training & inference timing,
and hardware environment details (CPU/GPU/MPS, RAM, OS, PyTorch version).
"""

import os
import sys
import json
import time
import platform
import psutil
import argparse
from typing import Dict, Any
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.seed import set_seed


def get_system_hardware_info() -> Dict[str, Any]:
    """Retrieves hardware and environment specifications."""
    device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    info = {
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "compute_device": device_str,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()

    return info


def run_experiment_tracker(
    exp_name: str = "ris_inverse_design_exp",
    seed: int = 42,
    config_dir: str = "experiments/configs",
) -> Dict[str, Any]:
    os.makedirs(config_dir, exist_ok=True)
    set_seed(seed)

    sys_info = get_system_hardware_info()

    data_dir = "data/processed"
    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")

    dataset_info = {
        "patterns_file": patterns_path,
        "responses_file": responses_path,
        "exists": os.path.exists(patterns_path) and os.path.exists(responses_path),
    }

    if dataset_info["exists"]:
        pats = np.load(patterns_path)
        res = np.load(responses_path)
        dataset_info["patterns_shape"] = list(pats.shape)
        dataset_info["responses_shape"] = list(res.shape)

    exp_record = {
        "experiment_name": exp_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": seed,
        "system_info": sys_info,
        "dataset_info": dataset_info,
    }

    save_path = os.path.join(config_dir, f"{exp_name}_config.json")
    with open(save_path, "w") as f:
        json.dump(exp_record, f, indent=2)

    print("=" * 60)
    print("EXPERIMENT MANAGEMENT TRACKER INITIALIZED")
    print(f"  Experiment Name: {exp_name}")
    print(f"  Compute Device : {sys_info['compute_device'].upper()}")
    print(f"  OS / RAM       : {sys_info['os_platform']} ({sys_info['total_ram_gb']} GB RAM)")
    print(f"  PyTorch        : {sys_info['pytorch_version']}")
    print(f"✓ Saved experiment metadata: {save_path}")
    print("=" * 60)

    return exp_record


if __name__ == "__main__":
    import numpy as np
    parser = argparse.ArgumentParser(description="Experiment System Tracker")
    parser.add_argument("--exp_name", type=str, default="default_experiment")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment_tracker(exp_name=args.exp_name, seed=args.seed)
