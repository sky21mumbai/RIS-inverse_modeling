"""
Large-Scale RIS Array Scaling Benchmark Script.

Benchmarks generation latency, total elements, memory consumption, and scaling throughput across 8x8 to 128x128 array sizes.
Saves large_array_scaling_report.json in experiments/results/large_scale_ris/.
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from large_scale_ris.large_array_scaling import LargeArrayScalingEngine
from utils.seed import set_seed


def run_array_scaling_benchmark(output_dir: str = "experiments/results/large_scale_ris"):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(42)

    base_cell = np.random.choice([0, 1], size=32).astype(np.uint8)
    engine = LargeArrayScalingEngine(base_unit_cell=base_cell)

    print("=" * 60)
    print("RUNNING LARGE-SCALE RIS ARRAY HIERARCHICAL SCALING BENCHMARK")
    print("=" * 60)

    results = engine.benchmark_scaling()

    for scale, info in results.items():
        print(f"  Grid {scale:7s} ({info['total_elements']:5d} Elements) -> Latency: {info['generation_latency_ms']:.4f} ms | RAM: {info['memory_consumption_kb']:.2f} KB")

    json_path = os.path.join(output_dir, "large_array_scaling_report.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("LARGE-SCALE SCALING BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"✓ Saved scaling report: {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large Array Scaling Benchmark")
    parser.add_argument("--output_dir", type=str, default="experiments/results/large_scale_ris")
    args = parser.parse_args()

    run_array_scaling_benchmark(output_dir=args.output_dir)
