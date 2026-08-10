"""
Hierarchical Multi-Scale RIS Array Generator.

Scales base 8x4 (32-bit) unit-cell topologies up to:
  - 16 x 16 (256-bit macro array)
  - 32 x 32 (1024-bit macro array)
  - 64 x 64 (4096-bit macro array)
using spatial gradient phase tiling and hierarchical replication.
"""

from typing import Dict, Any, Tuple
import numpy as np


class HierarchicalRISGenerator:
    """
    Generates large-scale macro RIS topologies from base unit-cell patterns.
    """

    def __init__(self, base_unit_cell: np.ndarray):
        """
        Args:
            base_unit_cell: (32,) or (8, 4) binary unit-cell array.
        """
        self.unit_grid = np.asarray(base_unit_cell, dtype=np.uint8).reshape(8, 4)

    def generate_array(self, grid_rows: int = 32, grid_cols: int = 32, phase_gradient: float = 0.0) -> np.ndarray:
        """
        Generates macro RIS array pattern of shape (grid_rows, grid_cols).

        Args:
            grid_rows: Target macro row dimension (e.g., 16, 32, 64).
            grid_cols: Target macro col dimension (e.g., 16, 32, 64).
            phase_gradient: Spatial phase tilt shift factor.

        Returns:
            (grid_rows, grid_cols) binary numpy array.
        """
        # Tile unit cell across macro grid
        reps_r = int(np.ceil(grid_rows / 8.0))
        reps_c = int(np.ceil(grid_cols / 4.0))

        tiled = np.tile(self.unit_grid, (reps_r, reps_c))[:grid_rows, :grid_cols]

        if phase_gradient > 0.0:
            # Apply spatial gradient mask shift for beam steering
            grad_mask = np.zeros((grid_rows, grid_cols), dtype=np.float32)
            for r in range(grid_rows):
                for c in range(grid_cols):
                    grad_mask[r, c] = np.sin(phase_gradient * (r + c))
            shift_mask = (grad_mask > 0.0).astype(np.uint8)
            tiled = np.bitwise_xor(tiled, shift_mask)

        return tiled

    def generate_all_scales() -> Dict[str, np.ndarray]:
        """Generates 16x16, 32x32, and 64x64 macro RIS arrays."""
        return {
            "16x16": self.generate_array(16, 16),
            "32x32": self.generate_array(32, 32),
            "64x64": self.generate_array(64, 64),
        }
