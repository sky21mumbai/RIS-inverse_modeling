"""
Design Memory & Replay Buffer for Autonomous RIS Optimization.

Stores top discovered binary topologies along with their rewards and predicted S11 spectra.
"""

from typing import List, Dict, Any, Tuple
import numpy as np


class RISDesignMemory:
    """
    Capacity-bounded design memory buffer sorting and storing top-performing topologies.
    """

    def __init__(self, max_capacity: int = 500):
        self.max_capacity = max_capacity
        self.memory: List[Dict[str, Any]] = []

    def add(self, pattern: np.ndarray, s11_mse: float, reward: float, pred_s11: np.ndarray):
        """
        Adds design entry to memory buffer.
        """
        entry = {
            "pattern": pattern.copy().tolist(),
            "s11_mse": float(s11_mse),
            "reward": float(reward),
            "pred_s11": pred_s11.copy().tolist(),
        }
        self.memory.append(entry)
        self.memory.sort(key=lambda x: x["reward"], reverse=True)

        if len(self.memory) > self.max_capacity:
            self.memory = self.memory[: self.max_capacity]

    def get_top_k(self, k: int = 10) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """Returns top k design entries."""
        top_k_list = self.memory[:k]
        top_k_pats = np.array([item["pattern"] for item in top_k_list], dtype=np.uint8)
        return top_k_list, top_k_pats
