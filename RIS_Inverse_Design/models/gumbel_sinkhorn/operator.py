"""
Gumbel-Sinkhorn Permutation Operator Module.

Converts 1024 continuous CVAE decoder outputs into discrete 32 binary RIS topology pixels:
  1024 continuous -> Reshape (32, 32) -> Gumbel noise -> Sinkhorn iterations -> Permutation matrix P
  -> Structural Vector SV [16 ones, 16 zeros]^T -> Binary 32 pixel topology vector (via STE).
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn

from .gumbel import GumbelSampler
from .sinkhorn import SinkhornOperator


class GumbelSinkhornOperator(nn.Module):
    """
    Gumbel-Sinkhorn Differentiable Discretization Operator for 32-bit RIS Topology.
    """

    def __init__(self, n_iters: int = 20, num_ones: int = 16, num_zeros: int = 16):
        super(GumbelSinkhornOperator, self).__init__()
        self.matrix_dim = num_ones + num_zeros  # 32
        self.num_ones = num_ones
        self.num_zeros = num_zeros

        self.gumbel = GumbelSampler()
        self.sinkhorn = SinkhornOperator(n_iters=n_iters)

        # Structural Vector SV = [1_1, ..., 1_16, 0_17, ..., 0_32]^T
        sv = torch.cat([torch.ones(num_ones), torch.zeros(num_zeros)])
        self.register_buffer("sv", sv)

    def forward(
        self,
        decoder_output: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            decoder_output: (batch_size, 1024) or (1024,) continuous outputs from CVAE decoder.
            temperature: Temperature parameter tau for Sinkhorn relaxation.
            hard: If True, returns exact binary values in {0, 1} via Straight-Through Estimator (STE).

        Returns:
            (batch_size, 32) tensor of discrete/soft binary RIS pixel topology.
        """
        if decoder_output.dim() == 1:
            decoder_output = decoder_output.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size = decoder_output.size(0)

        # Reshape 1024 -> (batch_size, 32, 32)
        logits_3d = decoder_output.view(batch_size, self.matrix_dim, self.matrix_dim)

        # Add Gumbel noise during training
        if self.training:
            gumbel_logits = self.gumbel(logits_3d, temperature=temperature)
        else:
            gumbel_logits = logits_3d / temperature

        # Apply Sinkhorn matrix normalization -> Permutation Matrix P
        perm_matrix = self.sinkhorn(gumbel_logits, temperature=1.0)  # (batch_size, 32, 32)

        # Structural vector multiplication y_soft = P * SV
        # SV shape: (32,), P shape: (batch_size, 32, 32) -> y_soft shape: (batch_size, 32)
        y_soft = torch.matmul(perm_matrix, self.sv)

        if hard or not self.training:
            # Exact top-k binarization to guarantee exactly num_ones (16) ones and num_zeros (16) zeros
            topk_indices = torch.topk(y_soft, k=self.num_ones, dim=1).indices
            y_hard = torch.zeros_like(y_soft)
            y_hard.scatter_(1, topk_indices, 1.0)
            y = y_hard - y_soft.detach() + y_soft
        else:
            y = y_soft

        if squeeze_output:
            y = y.squeeze(0)

        return y
