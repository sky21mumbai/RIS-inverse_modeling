"""
Sinkhorn Matrix Normalization Operator Module.

Computes iterative row and column log-space normalization over a 32x32 matrix (or batch),
yielding an approximately doubly stochastic permutation matrix P in [0, 1]^(32x32).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinkhornOperator(nn.Module):
    """
    Log-space Sinkhorn normalization operator to project continuous matrices onto the Birkhoff polytope.
    """

    def __init__(self, n_iters: int = 20, eps: float = 1e-8):
        super(SinkhornOperator, self).__init__()
        self.n_iters = n_iters
        self.eps = eps

    def forward(self, log_alpha: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Args:
            log_alpha: Logits of shape (batch_size, N, N) or (N, N), where N=32.
            temperature: Temperature parameter tau.

        Returns:
            Doubly stochastic matrix P of shape (batch_size, N, N) or (N, N).
        """
        log_alpha = log_alpha / temperature

        if log_alpha.dim() == 2:
            log_alpha = log_alpha.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        for _ in range(self.n_iters):
            # Row normalization: log_alpha - logsumexp(log_alpha, dim=2)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=2, keepdim=True)
            # Column normalization: log_alpha - logsumexp(log_alpha, dim=1)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)

        p = torch.exp(log_alpha)

        if squeeze_output:
            p = p.squeeze(0)

        return p
