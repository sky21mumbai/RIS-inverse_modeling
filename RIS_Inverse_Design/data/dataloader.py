"""
RIS Unit Cell Dataset and PyTorch DataLoader Utilities.

Dataset Formats Supported:
  - Processed NumPy dataset: patterns.npy (N, 32) and responses.npy (N, 402)
  - Raw CSV dataset: data/raw/csv_dataset/*.csv via RISCSVConverter auto-detection
"""

import os
from typing import Tuple, Optional, Dict, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

from .csv_converter import RISCSVConverter
from .preprocessing import S11Scaler


class RISDataset(Dataset):
    """
    PyTorch Dataset for Reconfigurable Intelligent Metasurface (RIS) unit cell patterns
    and their corresponding complex S11 electromagnetic responses.
    """

    def __init__(
        self,
        patterns_path: Optional[str] = None,
        responses_path: Optional[str] = None,
        csv_path: Optional[str] = None,
        patterns_array: Optional[np.ndarray] = None,
        responses_array: Optional[np.ndarray] = None,
        scaler: Optional[S11Scaler] = None,
        transform: Optional[torch.nn.Module] = None,
    ):
        """
        Args:
            patterns_path: Path to patterns.npy file (N, 32).
            responses_path: Path to responses.npy file (N, 402).
            csv_path: Optional path to raw CSV file for direct dataset loading.
            patterns_array: Optional pre-loaded patterns numpy array (N, 32).
            responses_array: Optional pre-loaded responses numpy array (N, 402).
            scaler: Optional S11Scaler for S11 response normalization.
            transform: Optional PyTorch transform for patterns.
        """
        if patterns_array is not None and responses_array is not None:
            self.patterns = np.asarray(patterns_array, dtype=np.float32)
            self.responses = np.asarray(responses_array, dtype=np.float32)
        elif csv_path and os.path.exists(csv_path):
            converter = RISCSVConverter()
            converter.load_csv(csv_path)
            patterns, responses = converter.validate_data()
            self.patterns = patterns.astype(np.float32)
            self.responses = responses.astype(np.float32)
        else:
            p_path = patterns_path or "data/processed/patterns.npy"
            r_path = responses_path or "data/processed/responses.npy"
            if not os.path.exists(p_path) or not os.path.exists(r_path):
                raise FileNotFoundError(
                    f"Dataset files not found at {p_path} or {r_path}. "
                    "Please run scripts/prepare_dataset.py or supply csv_path."
                )
            self.patterns = np.load(p_path).astype(np.float32)
            self.responses = np.load(r_path).astype(np.float32)

        assert len(self.patterns) == len(self.responses), (
            f"Mismatched dataset lengths: {len(self.patterns)} patterns vs {len(self.responses)} responses."
        )

        self.scaler = scaler
        if self.scaler is not None and not self.scaler.is_fitted:
            self.scaler.fit(self.responses)

        self.transform = transform

    def __len__(self) -> int:
        return len(self.patterns)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pattern = torch.from_numpy(self.patterns[idx])
        response_np = self.responses[idx]

        if self.scaler is not None:
            response_np = self.scaler.transform(response_np.reshape(1, -1)).squeeze(0)

        response = torch.from_numpy(response_np)

        if self.transform:
            pattern = self.transform(pattern)

        return pattern, response


def create_dataloaders(
    data_dir: str = "data/processed",
    csv_path: Optional[str] = None,
    batch_size: int = 128,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    use_scaler: bool = False,
    num_workers: int = 0,
    seed: int = 42,
) -> Dict[str, Union[DataLoader, S11Scaler]]:
    """
    Creates train, validation, and test PyTorch DataLoaders for RIS dataset.

    Args:
        data_dir: Directory containing patterns.npy and responses.npy.
        csv_path: Optional direct path to CSV file.
        batch_size: DataLoader batch size.
        train_split: Fraction of dataset for training.
        val_split: Fraction of dataset for validation.
        test_split: Fraction of dataset for testing.
        use_scaler: Whether to fit and apply S11Scaler normalization.
        num_workers: Number of subprocesses for data loading.
        seed: Random seed for dataset splitting reproducibility.

    Returns:
        Dictionary with keys 'train', 'val', 'test' mapping to DataLoaders, and optional 'scaler'.
    """
    scaler = S11Scaler() if use_scaler else None

    if csv_path and os.path.exists(csv_path):
        dataset = RISDataset(csv_path=csv_path, scaler=scaler)
    else:
        patterns_path = os.path.join(data_dir, "patterns.npy")
        responses_path = os.path.join(data_dir, "responses.npy")
        dataset = RISDataset(patterns_path=patterns_path, responses_path=responses_path, scaler=scaler)

    total_len = len(dataset)
    train_len = int(total_len * train_split)
    val_len = int(total_len * val_split)
    test_len = total_len - train_len - val_len

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len], generator=generator
    )

    dataloaders = {
        "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }

    if scaler is not None:
        scaler.save_scaler()
        dataloaders["scaler"] = scaler

    return dataloaders
