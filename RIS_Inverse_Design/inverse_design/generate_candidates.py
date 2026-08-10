"""
Candidate RIS Topology Generator using Trained CVAE Model.
Given a target S11 response, samples latent Gaussian vectors z ~ N(0, I) and decodes N continuous candidate topologies.
"""

import os
from typing import Optional, Union, Dict, Any
import numpy as np
import torch

from models.cvae.cvae import RIS_CVAE
from .sample_latent import sample_latent_vectors


class CandidateGenerator:
    """
    Generates N candidate continuous RIS topologies for a target S11 response.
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

    def generate(
        self,
        target_s11: Union[np.ndarray, torch.Tensor],
        num_candidates: int = 100,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generates N continuous candidate topologies (in [0, 1]) for a target S11.

        Args:
            target_s11: (402,) or (1, 402) target S11 spectrum.
            num_candidates: Number of candidate structures to sample.
            seed: Optional seed for reproducible latent sampling.

        Returns:
            (num_candidates, 32) float32 numpy array of continuous candidate topologies.
        """
        if isinstance(target_s11, np.ndarray):
            cond_tensor = torch.from_numpy(target_s11.astype(np.float32)).to(self.device)
        else:
            cond_tensor = target_s11.float().to(self.device)

        if cond_tensor.dim() == 1:
            cond_tensor = cond_tensor.unsqueeze(0)

        with torch.no_grad():
            candidates_tensor = self.model.sample(condition=cond_tensor, num_samples=num_candidates)

        return candidates_tensor.cpu().numpy().astype(np.float32)
