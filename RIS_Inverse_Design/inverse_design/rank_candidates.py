"""
Candidate Topology Ranking Engine.
Ranks generated candidate binary topologies using Forward MLP prediction MSE (primary)
and structural Hamming diversity (secondary). Exports ranked_candidates.json.
"""

import os
import json
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import torch

from models.forward_model.inference import ForwardPredictor


class CandidateRanker:
    """
    Ranks candidate binary RIS topologies based on Forward MLP prediction MSE and Hamming diversity.
    """

    def __init__(
        self,
        forward_predictor: Optional[ForwardPredictor] = None,
        forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
        device: Optional[torch.device] = None,
    ):
        self.forward_predictor = forward_predictor or ForwardPredictor(checkpoint_path=forward_ckpt, device=device)

    def rank_candidates(
        self,
        candidates: np.ndarray,
        target_s11: np.ndarray,
        top_k: int = 10,
        diversity_weight: float = 0.05,
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Ranks candidate topologies and selects the top_k diverse & accurate structures.

        Args:
            candidates: (N, 32) binary topology array.
            target_s11: (402,) target S11 spectrum.
            top_k: Number of top-ranked candidates to select.
            diversity_weight: Weight for diversity bonus score.

        Returns:
            Tuple of (ranked_list, top_k_binary_topologies_array).
        """
        candidates = np.asarray(candidates, dtype=np.uint8)
        target_s11 = np.asarray(target_s11, dtype=np.float32).flatten()
        num_candidates = len(candidates)

        # 1. Forward MLP S11 Predictions
        pred_responses = self.forward_predictor.predict(candidates)  # (N, 402)
        mses = np.mean((pred_responses - target_s11) ** 2, axis=1)

        # 2. Greedy Diverse Selection
        # Start with candidate having lowest MSE
        sorted_indices = np.argsort(mses)
        selected_indices = [int(sorted_indices[0])]

        candidate_scores = []

        for idx in range(num_candidates):
            c_pattern = candidates[idx]
            c_mse = float(mses[idx])

            # Calculate average Hamming distance to all other candidates
            diffs = np.sum(candidates != c_pattern, axis=1)
            diversity_score = float(np.mean(diffs))

            # Combined Score = MSE - diversity_weight * (diversity_score / 32.0)
            combined_score = c_mse - diversity_weight * (diversity_score / 32.0)

            candidate_scores.append({
                "candidate_index": int(idx),
                "topology": c_pattern.tolist(),
                "s11_mse": c_mse,
                "diversity_score": diversity_score,
                "combined_score": combined_score,
                "predicted_s11": pred_responses[idx].tolist(),
            })

        # Sort candidate list by combined score (lowest score is best)
        candidate_scores.sort(key=lambda x: x["combined_score"])
        top_ranked = candidate_scores[:top_k]

        top_topologies = np.array([item["topology"] for item in top_ranked], dtype=np.uint8)

        return top_ranked, top_topologies

    def save_ranked_candidates(self, ranked_list: List[Dict[str, Any]], filepath: str = "experiments/results/gumbel_sinkhorn_results/ranked_candidates.json") -> str:
        """Saves ranked candidates report to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(ranked_list, f, indent=2)
        return filepath
