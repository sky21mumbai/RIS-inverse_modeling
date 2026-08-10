"""
Active Learning Query Sampler.

Combines Monte Carlo Dropout Prediction Uncertainty (epistemic) and Max-Min Hamming Diversity
to select the most informative candidate topologies for CST solver query execution.
"""

from typing import Tuple, List
import numpy as np
import torch

from models.forward_model.inference import ForwardPredictor


class ActiveLearningSampler:
    """
    Selects informative queries balancing high prediction uncertainty and high structural diversity.
    """

    def __init__(self, forward_predictor: ForwardPredictor):
        self.forward_predictor = forward_predictor

    def select_queries(
        self,
        candidate_patterns: np.ndarray,
        query_budget: int = 50,
        uncertainty_weight: float = 0.7,
        mc_samples: int = 20,
    ) -> List[int]:
        """
        Selects query_budget indices from candidate_patterns pool.

        Args:
            candidate_patterns: (N, 32) pool of binary candidate patterns.
            query_budget: Number of candidates to select for CST query.
            uncertainty_weight: Weight for uncertainty score vs diversity score.

        Returns:
            List of selected candidate pool indices.
        """
        num_candidates = len(candidate_patterns)
        pats_tensor = torch.from_numpy(candidate_patterns.astype(np.float32)).to(self.forward_predictor.device)

        # 1. Epistemic Uncertainty via Monte Carlo Dropout
        self.forward_predictor.model.train()
        stochastic_preds = []
        with torch.no_grad():
            for _ in range(mc_samples):
                stochastic_preds.append(self.forward_predictor.model(pats_tensor).cpu().numpy())

        mc_arr = np.array(stochastic_preds)  # (mc_samples, N, 402)
        unc_scores = np.mean(np.var(mc_arr, axis=0), axis=1)  # (N,)
        unc_scores_norm = unc_scores / (np.max(unc_scores) + 1e-8)

        # 2. Greedy Max-Min Diversity Selection
        selected_indices = [int(np.argmax(unc_scores_norm))]

        for _ in range(1, min(query_budget, num_candidates)):
            selected_patterns = candidate_patterns[selected_indices]
            # Minimum Hamming distance to currently selected queries
            diffs = candidate_patterns[:, None, :] != selected_patterns[None, :, :]
            min_hamming = np.min(np.sum(diffs, axis=-1), axis=1)  # (N,)
            div_scores_norm = min_hamming / 32.0

            combined_score = uncertainty_weight * unc_scores_norm + (1.0 - uncertainty_weight) * div_scores_norm
            combined_score[selected_indices] = -1e9  # Prevent re-selecting

            next_idx = int(np.argmax(combined_score))
            selected_indices.append(next_idx)

        return selected_indices
