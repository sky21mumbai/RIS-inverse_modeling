"""
Multi-Objective Pareto Optimization Engine for RIS Unit-Cell Topology Design.

Optimizes 4 competing objective functions:
  1. Obj 1: S11 Prediction MSE Error (min)
  2. Obj 2: -10 dB Operating Reflection Bandwidth Points (max)
  3. Obj 3: Fabrication Complexity / Isolated Pixel Count (min)
  4. Obj 4: Pairwise Structural Hamming Diversity (max)
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import torch

from models.forward_model.inference import ForwardPredictor
from inverse_design.binary_generator import BinaryCandidateGenerator


class ParetoOptimizer:
    """
    Computes non-dominated Pareto front topologies across 4 competing objectives.
    """

    def __init__(
        self,
        forward_predictor: ForwardPredictor,
        bin_generator: BinaryCandidateGenerator,
    ):
        self.forward_predictor = forward_predictor
        self.bin_generator = bin_generator

    def evaluate_objectives(self, candidates: np.ndarray, target_s11: np.ndarray) -> np.ndarray:
        """
        Evaluates 4 objective values for batch of candidate topologies.
        Returns objective matrix of shape (N, 4) where lower is better for all columns:
          Col 0: S11 MSE Error (min)
          Col 1: Negative -10 dB Bandwidth Points (-max -> min)
          Col 2: Isolated Pixel Count (min)
          Col 3: Negative Mean Hamming Distance (-max -> min)
        """
        num_candidates = len(candidates)
        preds = self.forward_predictor.predict(candidates)

        # 1. Obj 1: S11 MSE
        mses = np.mean((preds - target_s11) ** 2, axis=1)

        # 2. Obj 2: Negative Bandwidth Points (-max)
        mags = np.sqrt(preds[:, :201] ** 2 + preds[:, 201:] ** 2)
        bws = np.sum(mags <= 0.316, axis=1)
        neg_bws = -bws.astype(np.float32)

        # 3. Obj 3: Isolated Pixel Count
        isolated_counts = []
        for pat in candidates:
            grid = pat.reshape(8, 4)
            iso = 0
            for r in range(8):
                for c in range(4):
                    if grid[r, c] == 1:
                        neighbors = 0
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 4:
                                neighbors += grid[nr, nc]
                        if neighbors == 0:
                            iso += 1
            isolated_counts.append(iso)
        isolated_counts = np.array(isolated_counts, dtype=np.float32)

        # 4. Obj 4: Negative Hamming Distance to mean pattern
        mean_pat = np.mean(candidates, axis=0)
        hamming_dists = np.sum(candidates != (mean_pat >= 0.5), axis=1)
        neg_hamming = -hamming_dists.astype(np.float32)

        return np.column_stack([mses, neg_bws, isolated_counts, neg_hamming])

    def find_pareto_front(
        self,
        target_s11: np.ndarray,
        num_candidates: int = 500,
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Generates candidates and extracts non-dominated Pareto front.
        """
        candidates = self.bin_generator.generate_binary(target_s11, num_candidates=num_candidates)
        obj_matrix = self.evaluate_objectives(candidates, target_s11)  # (N, 4)

        # Non-dominated sorting
        is_pareto = np.ones(num_candidates, dtype=bool)
        for i in range(num_candidates):
            for j in range(num_candidates):
                if i != j:
                    if np.all(obj_matrix[j] <= obj_matrix[i]) and np.any(obj_matrix[j] < obj_matrix[i]):
                        is_pareto[i] = False
                        break

        pareto_indices = np.where(is_pareto)[0]
        pareto_candidates = candidates[pareto_indices]

        pareto_results = []
        for idx in pareto_indices:
            objs = obj_matrix[idx]
            pareto_results.append({
                "candidate_index": int(idx),
                "topology": candidates[idx].tolist(),
                "s11_mse": float(objs[0]),
                "bandwidth_points": int(-objs[1]),
                "isolated_pixel_count": int(objs[2]),
                "hamming_distance": float(-objs[3]),
            })

        return pareto_results, pareto_candidates
