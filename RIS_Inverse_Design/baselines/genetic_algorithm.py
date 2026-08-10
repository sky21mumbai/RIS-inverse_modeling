"""
Baseline 3: Genetic Algorithm (GA) Heuristic Optimization Baseline.

Uses tournament selection, single-point crossover, and bit-flip mutation to optimize binary topologies.
Evaluates candidates using Forward Predictor model.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import torch

from models.forward_model.inference import ForwardPredictor


class GeneticAlgorithmBaseline:
    """
    Genetic Algorithm Optimizer for Binary RIS Topology Inverse Design.
    """

    def __init__(
        self,
        forward_predictor: ForwardPredictor,
        pop_size: int = 100,
        generations: int = 50,
        mutation_rate: float = 0.05,
        crossover_rate: float = 0.8,
    ):
        self.forward_predictor = forward_predictor
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

    def optimize(self, target_s11: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Runs GA population optimization for target S11.

        Args:
            target_s11: (402,) target S11 spectrum.

        Returns:
            Tuple of (best_binary_topology, best_mse, execution_time_seconds).
        """
        import time
        start_time = time.time()

        # Initialize random population with 16 ones and 16 zeros
        pop = np.zeros((self.pop_size, 32), dtype=np.uint8)
        for i in range(self.pop_size):
            idx = np.random.choice(32, size=16, replace=False)
            pop[i, idx] = 1

        best_mse = float("inf")
        best_pattern = pop[0]

        for gen in range(self.generations):
            preds = self.forward_predictor.predict(pop)
            mses = np.mean((preds - target_s11) ** 2, axis=1)

            current_best_idx = np.argmin(mses)
            if mses[current_best_idx] < best_mse:
                best_mse = float(mses[current_best_idx])
                best_pattern = pop[current_best_idx].copy()

            # Tournament selection
            new_pop = []
            while len(new_pop) < self.pop_size:
                i1, i2 = np.random.choice(self.pop_size, size=2, replace=False)
                parent1 = pop[i1] if mses[i1] < mses[i2] else pop[i2]

                j1, j2 = np.random.choice(self.pop_size, size=2, replace=False)
                parent2 = pop[j1] if mses[j1] < mses[j2] else pop[j2]

                # Crossover
                if np.random.rand() < self.crossover_rate:
                    pt = np.random.randint(1, 31)
                    child = np.concatenate([parent1[:pt], parent2[pt:]])
                else:
                    child = parent1.copy()

                # Mutation
                mask = np.random.rand(32) < self.mutation_rate
                child[mask] = 1 - child[mask]

                new_pop.append(child)

            pop = np.array(new_pop, dtype=np.uint8)

        elapsed = time.time() - start_time
        return best_pattern, best_mse, elapsed
