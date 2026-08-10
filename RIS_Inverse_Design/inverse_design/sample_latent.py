"""
Latent Space Random Sampling Utilities for CVAE Inverse Design.
"""

from typing import Optional
import torch


def sample_latent_vectors(
    num_samples: int,
    latent_dim: int = 64,
    device: Optional[torch.device] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Draws num_samples i.i.d. Gaussian latent vectors z ~ N(0, I).

    Args:
        num_samples: Number of latent vectors to sample.
        latent_dim: Latent dimension (default 64).
        device: PyTorch device.
        seed: Optional random seed for reproducible sampling.

    Returns:
        (num_samples, latent_dim) float32 Tensor.
    """
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(num_samples, latent_dim, device=device, generator=generator)
    return torch.randn(num_samples, latent_dim, device=device)
