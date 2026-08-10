"""
Gumbel Noise Sampler Module.

Generates i.i.d. Gumbel(0, 1) noise vectors:
  G = -log(-log(U + eps) + eps), where U ~ Uniform(0, 1)
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class GumbelSampler(nn.Module):
    """
    Gumbel Noise Sampler for Gumbel-Softmax / Gumbel-Sinkhorn differentiable sampling.
    """

    def __init__(self, eps: float = 1e-20):
        super(GumbelSampler, self).__init__()
        self.eps = eps

    def sample_gumbel(self, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        """
        Samples Gumbel noise with given shape.
        """
        u = torch.rand(shape, device=device)
        return -torch.log(-torch.log(u + self.eps) + self.eps)

    def forward(self, logits: torch.Tensor, temperature: float = 1.0, hard: bool = False) -> torch.Tensor:
        """
        Adds Gumbel noise to logits and scales by temperature.

        Args:
            logits: Logit tensor of arbitrary shape.
            temperature: Temperature hyperparameter tau.
            hard: Whether to apply hard Gumbel sampling.

        Returns:
            Logits with Gumbel noise added.
        """
        if self.training:
            gumbel_noise = self.sample_gumbel(logits.shape, device=logits.device)
            return (logits + gumbel_noise) / temperature
        return logits / temperature
