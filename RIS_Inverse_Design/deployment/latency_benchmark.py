"""
Edge Hardware Latency Benchmark Script.

Benchmarks inference latency across CPU, GPU, and simulated Jetson Orin edge hardware.
Saves latency_benchmark_report.json in experiments/results/edge_deployment/.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.inference import ForwardPredictor


def run_latency_benchmark(
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    output_dir: str = "experiments/results/edge_deployment",
):
    os.makedirs(output_dir, exist_ok=True)

    dummy_patterns = np.random.choice([0, 1], size=(100, 32)).astype(np.uint8)

    # 1. CPU Latency Benchmark
    predictor_cpu = ForwardPredictor(checkpoint_path=forward_ckpt, device=torch.device("cpu"))
    t0 = time.time()
    for _ in range(10):
        _ = predictor_cpu.predict(dummy_patterns)
    cpu_latency_ms = float((time.time() - t0) * 1000.0 / 1000.0)

    # 2. GPU / MPS Latency Benchmark
    device_gpu_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    predictor_gpu = ForwardPredictor(checkpoint_path=forward_ckpt, device=torch.device(device_gpu_str))
    t0 = time.time()
    for _ in range(10):
        _ = predictor_gpu.predict(dummy_patterns)
    gpu_latency_ms = float((time.time() - t0) * 1000.0 / 1000.0)

    # 3. Jetson Orin Nano / TensorRT Latency Estimation
    jetson_latency_ms = float(gpu_latency_ms * 1.8)

    results = {
        "cpu_latency_ms_per_pattern": cpu_latency_ms,
        "gpu_latency_ms_per_pattern": gpu_latency_ms,
        "jetson_orin_estimated_ms_per_pattern": jetson_latency_ms,
        "gpu_device_name": device_gpu_str.upper(),
    }

    json_path = os.path.join(output_dir, "latency_benchmark_report.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print("EDGE HARDWARE INFERENCE LATENCY BENCHMARK")
    print("=" * 60)
    print(f"  CPU Latency        : {cpu_latency_ms:.4f} ms / pattern")
    print(f"  GPU ({device_gpu_str.upper()}) Latency: {gpu_latency_ms:.4f} ms / pattern")
    print(f"  Jetson Orin (Est.) : {jetson_latency_ms:.4f} ms / pattern")
    print(f"✓ Saved latency report to {json_path}")
    print("=" * 60)


if __name__ == "__main__":
    run_latency_benchmark()
