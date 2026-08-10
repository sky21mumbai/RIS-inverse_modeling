"""
Dataset Preparation Script for RIS Inverse Design.
Generates electromagnetic dataset (patterns.npy, responses.npy, metadata.json) using CST simulation engine.
"""

import os
import sys
import json
import argparse
from datetime import datetime
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.run_simulation import CSTSimulator
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for RIS inverse design.")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of dataset samples.")
    parser.add_argument("--mode", type=str, default="mock", choices=["mock", "cst"], help="Simulation mode.")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory for processed dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset generation.")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print(f"STARTING RIS DATASET GENERATION PIPELINE ({args.num_samples} SAMPLES)")
    print(f"  Mode           : {args.mode.upper()}")
    print(f"  Output Directory: {args.output_dir}")
    print(f"  Random Seed    : {args.seed}")
    print("=" * 60)

    # 1. Generate 32-bit binary RIS patterns (8x4 pixels)
    patterns = np.random.randint(0, 2, size=(args.num_samples, 32)).astype(np.uint8)

    # 2. Instantiate CST Simulator Abstraction
    simulator = CSTSimulator(
        mode=args.mode,
        freq_start=4.0,
        freq_end=20.0,
        freq_step=0.08,
    )

    responses = np.zeros((args.num_samples, 402), dtype=np.float32)

    # 3. Simulate / Synthesize S11 responses
    print("\nRunning Electromagnetic Simulations...")
    for i in tqdm(range(args.num_samples), desc="Generating S11 Responses"):
        s11_vec, success = simulator.run_solver(patterns[i])
        responses[i] = s11_vec

    # 4. Save Dataset Files
    patterns_path = os.path.join(args.output_dir, "patterns.npy")
    responses_path = os.path.join(args.output_dir, "responses.npy")
    metadata_path = os.path.join(args.output_dir, "metadata.json")

    np.save(patterns_path, patterns)
    np.save(responses_path, responses)

    metadata = {
        "num_samples": int(args.num_samples),
        "pattern_dim": 32,
        "s11_dim": 402,
        "frequency_range_ghz": [4.0, 20.0],
        "frequency_step_ghz": 0.08,
        "num_frequency_points": 201,
        "generation_mode": args.mode,
        "timestamp": datetime.now().isoformat(),
        "random_seed": int(args.seed),
        "dataset_files": {
            "patterns": "patterns.npy",
            "responses": "responses.npy"
        }
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("DATASET GENERATION COMPLETED SUCCESSFULLY")
    print(f"  patterns.npy  : shape {patterns.shape}, dtype {patterns.dtype}")
    print(f"  responses.npy : shape {responses.shape}, dtype {responses.dtype}")
    print(f"  metadata.json : {metadata_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
