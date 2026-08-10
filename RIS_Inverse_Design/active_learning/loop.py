"""
Active Learning Retraining Loop Engine.

Iteratively queries CST simulation engine on active learning selected queries
and retrains the Forward Predictor model.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cst_simulation.run_simulation import CSTSimulator
from models.forward_model.mlp import ModelB_BatchNorm
from models.forward_model.inference import ForwardPredictor
from active_learning.sampler import ActiveLearningSampler


class ActiveLearningLoop:
    """
    Manages Active Learning dataset expansion and Forward Predictor fine-tuning.
    """

    def __init__(
        self,
        forward_model: nn.Module,
        device: torch.device,
        initial_patterns: np.ndarray,
        initial_responses: np.ndarray,
    ):
        self.device = device
        self.model = forward_model.to(device)
        self.cst_sim = CSTSimulator(mode="mock")

        self.train_patterns = initial_patterns.copy()
        self.train_responses = initial_responses.copy()

    def run_iteration(
        self,
        unlabeled_pool: np.ndarray,
        query_budget: int = 50,
        mode: str = "active",
        epochs: int = 15,
    ) -> float:
        """
        Executes one Active Learning iteration.

        Args:
            unlabeled_pool: (N_pool, 32) unlabeled candidate patterns.
            query_budget: Number of candidates to query CST solver.
            mode: 'active' (Uncertainty+Diversity) or 'random'.
            epochs: Retraining epoch count.

        Returns:
            Validation MSE loss after retraining.
        """
        predictor = ForwardPredictor(device=self.device)
        predictor.model = self.model

        if mode == "active":
            sampler = ActiveLearningSampler(predictor)
            query_idx = sampler.select_queries(unlabeled_pool, query_budget=query_budget)
        else:
            query_idx = np.random.choice(len(unlabeled_pool), size=query_budget, replace=False).tolist()

        query_patterns = unlabeled_pool[query_idx]
        new_responses = []

        # Execute CST simulations on selected queries
        for pat in query_patterns:
            s11, _ = self.cst_sim.run_simulation(pattern=pat)
            new_responses.append(s11)

        new_responses_arr = np.array(new_responses, dtype=np.float32)

        # Append to active training set
        self.train_patterns = np.concatenate([self.train_patterns, query_patterns], axis=0)
        self.train_responses = np.concatenate([self.train_responses, new_responses_arr], axis=0)

        # Retrain model on augmented training set
        optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        criterion = nn.MSELoss()

        pats_t = torch.from_numpy(self.train_patterns.astype(np.float32)).to(self.device)
        res_t = torch.from_numpy(self.train_responses.astype(np.float32)).to(self.device)

        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            preds = self.model(pats_t)
            loss = criterion(preds, res_t)
            loss.backward()
            optimizer.step()

        return float(loss.item())
