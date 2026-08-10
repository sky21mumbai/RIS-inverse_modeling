"""
PyTorch CVAEDataset for Conditional Variational Autoencoder Inverse Design.

Loads patterns.npy (32 binary variables) and responses.npy (402 complex S11 response features)
and returns (pattern, condition) sample tuples.
"""

import os
from typing import Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class CVAEDataset(Dataset):
    """
    PyTorch Dataset for CVAE Inverse Design Model.
    Each sample returns:
      - pattern: (32,) float32 tensor representing RIS binary topology.
      - condition: (402,) float32 tensor representing S11 EM response.
    """

    def __init__(
        self,
        patterns_path: str = "data/processed/patterns.npy",
        responses_path: str = "data/processed/responses.npy",
        transform: Optional[torch.nn.Module] = None,
    ):
        if not os.path.exists(patterns_path) or not os.path.exists(responses_path):
            raise FileNotFoundError(f"Dataset files missing at {patterns_path} or {responses_path}.")

        self.patterns = np.load(patterns_path).astype(np.float32)
        self.responses = np.load(responses_path).astype(np.float32)
        self.transform = transform

        assert len(self.patterns) == len(self.responses), (
            f"Dataset length mismatch: {len(self.patterns)} patterns vs {len(self.responses)} responses."
        )

    def __len__(self) -> int:
        return len(self.patterns)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pattern = torch.from_numpy(self.patterns[idx])
        condition = torch.from_numpy(self.responses[idx])

        if self.transform:
            pattern = self.transform(pattern)

        return pattern, condition


def create_cvae_dataloaders(
    data_dir: str = "data/processed",
    batch_size: int = 128,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
) -> dict:
    """
    Creates train, validation, and test PyTorch DataLoaders for CVAE model.
    """
    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")

    dataset = CVAEDataset(patterns_path=patterns_path, responses_path=responses_path)

    total_len = len(dataset)
    train_len = int(total_len * train_split)
    val_len = int(total_len * val_split)
    test_len = total_len - train_len - val_len

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len], generator=generator
    )

    return {
        "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
