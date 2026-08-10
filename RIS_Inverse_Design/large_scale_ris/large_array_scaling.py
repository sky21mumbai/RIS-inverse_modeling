"""
Multi-Scale Large RIS Array Hierarchical Generator & Memory-Efficient Inference.

Scales base unit-cell topologies up to 8x8 (64), 16x16 (256), 32x32 (1024), 64x64 (4096), and 128x128 (16,384) elements.
"""

from typing import Dict, Any, Tuple
import time
import numpy as np


class LargeArrayScalingEngine:
    """
    Hierarchical tiling generator supporting up to 128x128 (16,384 elements) RIS arrays.
    """

    def __init__(self, base_unit_cell: np.ndarray):
        self.unit_cell = np.asarray(base_unit_cell, dtype=np.uint8).reshape(8, 4)

    def generate_large_array(self, rows: int, cols: int) -> np.ndarray:
        """
        Generates macro RIS array of shape (rows, cols) using memory-efficient tile replication.
        """
        reps_r = int(np.ceil(rows / 8.0))
        reps_c = int(np.ceil(cols / 4.0))
        macro = np.tile(self.unit_cell, (reps_r, reps_c))[:rows, :cols]
        return macro

    def benchmark_scaling(self) -> Dict[str, Dict[str, Any]]:
        """Benchmarks array generation across scales 8x8 to 128x128."""
        scales = [(8, 8), (16, 16), (32, 32), (64, 64), (128, 128)]
        benchmark = {}

        for r, c in scales:
            num_elements = r * c
            t0 = time.perf_counter()
            arr = self.generate_large_array(r, c)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            memory_bytes = arr.nbytes

            label = f"{r}x{c}"
            benchmark[label] = {
                "grid_dimensions": [r, c],
                "total_elements": num_elements,
                "generation_latency_ms": float(latency_ms),
                "memory_consumption_kb": float(memory_bytes / 1024.0),
            }

        return benchmark
