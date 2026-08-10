"""
Discrete Binary RIS Topology Generator using CVAE + Gumbel-Sinkhorn Operator.
Given a target S11 EM response, samples Gaussian latent vectors z and outputs N discrete binary RIS unit-cell topologies in {0, 1}^32.
Supports batch generation for large-scale candidate sampling (e.g. 1000+ candidates).
"""

import os
from typing import Optional, Union
import numpy as np
import torch

from models.cvae.cvae import RIS_CVAE


class BinaryCandidateGenerator:
    """
    Generates N discrete binary candidate topologies in {0, 1}^32 for a target S11 response.
    """

    def __init__(
        self,
        cvae_model: Optional[RIS_CVAE] = None,
        checkpoint_path: str = "experiments/checkpoints/cvae/best_cvae.pt",
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

        if cvae_model is not None:
            self.model = cvae_model.to(self.device)
        else:
            self.model = RIS_CVAE(pattern_dim=32, s11_dim=402, latent_dim=64).to(self.device)
            if os.path.exists(checkpoint_path):
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict, strict=False)

        self.model.eval()

    def generate_binary(
        self,
        target_s11: Union[np.ndarray, torch.Tensor],
        num_candidates: int = 1000,
        batch_size: int = 256,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generates N discrete binary candidate topologies in {0, 1}^32 for a target S11 via batch sampling.

        Args:
            target_s11: (402,) or (1, 402) target S11 spectrum.
            num_candidates: Total number of candidate binary structures to sample (e.g. 1000).
            batch_size: Sub-batch size for memory-efficient generation.
            temperature: Gumbel-Sinkhorn temperature tau.
            seed: Optional random seed.

        Returns:
            (num_candidates, 32) uint8 numpy array of discrete binary candidate topologies.
        """
        if seed is not None:
            torch.manual_seed(seed)

        if isinstance(target_s11, np.ndarray):
            cond_tensor = torch.from_numpy(target_s11.astype(np.float32)).to(self.device)
        else:
            cond_tensor = target_s11.float().to(self.device)

        if cond_tensor.dim() == 1:
            cond_tensor = cond_tensor.unsqueeze(0)

        candidates_list = []
        num_generated = 0

        while num_generated < num_candidates:
            current_batch = min(batch_size, num_candidates - num_generated)
            with torch.no_grad():
                bin_batch = self.model.sample_binary(
                    condition=cond_tensor,
                    num_samples=current_batch,
                    temperature=temperature,
                    hard=True,
                )
            candidates_list.append(bin_batch.cpu().numpy().astype(np.uint8))
            num_generated += current_batch

        return np.concatenate(candidates_list, axis=0)
