"""
Multi-Start Physics-Guided Latent Optimization Engine.

Initializes M = 100 parallel Gaussian latent vectors z_1, ..., z_M ~ N(0, I)
and optimizes them via Adam gradient descent using frozen Forward Predictor model:
  Loss(z) = || ForwardMLP(GumbelSinkhorn(Decoder(z, target_s11))) - target_s11 ||^2
            + lambda_z * ||z||^2 + lambda_bin * sum(y * (1 - y))
"""

import os
from typing import Tuple, Dict, Any, Optional, List, Union
import numpy as np
import torch
import torch.optim as optim

from models.cvae.cvae import RIS_CVAE
from models.forward_model.inference import ForwardPredictor


class MultiStartLatentOptimizer:
    """
    Multi-start latent space optimizer running M parallel gradient descent starts to find optimal binary topologies.
    """

    def __init__(
        self,
        cvae_model: RIS_CVAE,
        forward_predictor: ForwardPredictor,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.cvae = cvae_model.to(self.device)
        self.forward_model = forward_predictor.model.to(self.device)

        self.cvae.eval()
        self.forward_model.eval()

        for param in self.cvae.parameters():
            param.requires_grad = False
        for param in self.forward_model.parameters():
            param.requires_grad = False

    def optimize(
        self,
        target_s11: Union[np.ndarray, torch.Tensor],
        num_starts: int = 100,
        steps: int = 80,
        lr: float = 0.05,
        lambda_z: float = 1e-4,
        lambda_bin: float = 0.01,
        temperature: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """
        Optimizes M parallel latent starts to minimize target S11 prediction error.

        Args:
            target_s11: (402,) target S11 spectrum.
            num_starts: Number of parallel multi-starts M (default 100).
            steps: Optimization step count.
            lr: Learning rate.
            lambda_z: L2 latent vector regularization weight.
            lambda_bin: Binary entropy/consistency penalty weight.
            temperature: Gumbel-Sinkhorn temperature tau.

        Returns:
            Tuple of (best_binary_pattern, best_pred_s11, best_mse_loss, all_binary_candidates_array).
        """
        if isinstance(target_s11, np.ndarray):
            cond_tensor = torch.from_numpy(target_s11.astype(np.float32)).to(self.device)
        else:
            cond_tensor = target_s11.float().to(self.device)

        if cond_tensor.dim() == 1:
            cond_tensor = cond_tensor.unsqueeze(0)

        # Replicate target_s11 for M parallel starts -> (M, 402)
        cond_batch = cond_tensor.repeat(num_starts, 1)

        # Initialize M random latent vectors z ~ N(0, I)
        z = torch.randn(num_starts, self.cvae.latent_dim, device=self.device, requires_grad=True)

        from utils.physics_constraints import PhysicsConstrainedLoss
        from utils.fabrication_constraints import FabricationConstraintLoss

        physics_loss_fn = PhysicsConstrainedLoss(weight_s11=1.0, weight_resonance=0.5, weight_bandwidth=0.3)
        fab_loss_fn = FabricationConstraintLoss(weight_isolated=0.2, weight_smoothness=0.1)

        optimizer = optim.Adam([z], lr=lr)

        for step in range(steps):
            optimizer.zero_grad()

            raw_dec = self.cvae.decoder(z, cond_batch)
            soft_y = self.cvae.gumbel_sinkhorn(raw_dec, temperature=temperature, hard=False)

            pred_s11 = self.forward_model(soft_y)

            # Physics-constrained loss
            p_loss, _ = physics_loss_fn(pred_s11, cond_batch)

            # Fabrication constraint loss
            f_loss, _ = fab_loss_fn(soft_y)

            # Latent L2 Regularization
            z_reg = torch.mean(z ** 2)

            # Binary Consistency Penalty sum(y * (1 - y))
            bin_pen = torch.mean(torch.sum(soft_y * (1.0 - soft_y), dim=1))

            total_loss = p_loss + f_loss + lambda_z * z_reg + lambda_bin * bin_pen

            total_loss.backward()
            optimizer.step()

        # Final Evaluation after optimization
        with torch.no_grad():
            raw_dec = self.cvae.decoder(z, cond_batch)
            hard_binary = self.cvae.gumbel_sinkhorn(raw_dec, temperature=temperature, hard=True)
            final_preds = self.forward_model(hard_binary)

            final_mses = torch.mean((final_preds - cond_batch) ** 2, dim=1).cpu().numpy()

        best_idx = int(np.argmin(final_mses))
        best_pattern = hard_binary[best_idx].cpu().numpy().astype(np.uint8)
        best_pred_s11 = final_preds[best_idx].cpu().numpy()
        best_mse = float(final_mses[best_idx])
        all_candidates = hard_binary.cpu().numpy().astype(np.uint8)

        return best_pattern, best_pred_s11, best_mse, all_candidates


# Alias for backward compatibility
PhysicsGuidedOptimizer = MultiStartLatentOptimizer
