"""
Discretization Utilities for Candidate RIS Topologies.
"""

from typing import Union
import numpy as np
import torch


def discretize_continuous_topology(
    continuous_topology: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Binarizes continuous candidate topology values into exact binary {0, 1} elements.

    Args:
        continuous_topology: Array/Tensor of continuous values in [0, 1].
        threshold: Threshold value for binarization (default 0.5).

    Returns:
        Array/Tensor of discrete binary values in {0, 1}.
    """
    if isinstance(continuous_topology, torch.Tensor):
        return (continuous_topology >= threshold).float()
    arr = np.asarray(continuous_topology, dtype=np.float32)
    return (arr >= threshold).astype(np.uint8)
