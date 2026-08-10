"""
RIS 8x4 Binary Pattern Topology Translator and Visualization Utilities.
Translates 32-bit binary codes to 2D symmetric grid layouts, physical dimension coordinates,
and generates CST-compatible geometry descriptions.
"""

import os
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt


class PatternTranslator:
    """
    Translates 32-dimensional binary vector to physical unit cell parameters.
    The unit cell comprises two mirror-symmetric regions along the y-axis (8x4 pixels each),
    separated by a 0.3 mm gap for Positive-Intrinsic-Negative (PIN) diode loading (SMP1320-040LF).
    Base structure:
      - Ground plane: 10.0 mm (x) x 8.0 mm (y) x 0.035 mm (z)
      - Substrate: 10.0 mm (x) x 8.0 mm (y) x 1.5 mm (z), Er = 2.65
      - Top metal pixels: 8 rows x 4 columns per symmetric half, each pixel 1.0 mm x 1.0 mm
    """

    def __init__(
        self,
        grid_rows: int = 8,
        grid_cols: int = 4,
        pixel_size_x: float = 1.0,  # mm
        pixel_size_y: float = 1.0,  # mm
        diode_gap: float = 0.3,    # mm
        substrate_er: float = 2.65,
        substrate_h: float = 1.5,   # mm
        copper_thickness: float = 0.035, # mm
    ):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.num_pixels = grid_rows * grid_cols  # 32
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y
        self.diode_gap = diode_gap
        self.substrate_er = substrate_er
        self.substrate_h = substrate_h
        self.copper_thickness = copper_thickness

        # Total unit cell dimensions
        self.total_y = grid_rows * pixel_size_y  # 8.0 mm
        self.total_x = (2 * grid_cols * pixel_size_x) + diode_gap  # 2 * 4.0 + 0.3 = 8.3 mm (or padded to 10.0 mm)
        self.half_x = self.total_x / 2.0  # 4.15 mm

    def vector_to_matrix(self, pattern_vec: np.ndarray) -> np.ndarray:
        """
        Reshapes a 32-dim binary vector into an 8x4 grid matrix.

        Args:
            pattern_vec: (32,) binary array (0 or 1).

        Returns:
            (8, 4) 2D binary grid.
        """
        pattern_vec = np.asarray(pattern_vec, dtype=np.uint8).flatten()
        assert pattern_vec.size == self.num_pixels, f"Expected {self.num_pixels} elements, got {pattern_vec.size}."
        return pattern_vec.reshape((self.grid_rows, self.grid_cols))

    def matrix_to_full_symmetric(self, matrix_8x4: np.ndarray) -> np.ndarray:
        """
        Mirrors an 8x4 half-pattern along the y-axis to create the full 8x8 symmetric unit cell layout.

        Args:
            matrix_8x4: (8, 4) half-unit pattern matrix.

        Returns:
            (8, 8) full symmetric topology matrix.
        """
        return np.hstack([np.fliplr(matrix_8x4), matrix_8x4])

    def get_geometry_description(self, pattern_vec: np.ndarray) -> Dict[str, Any]:
        """
        Generates a complete geometry description dictionary that CST Studio Suite or
        visualization tools can consume.

        Args:
            pattern_vec: (32,) binary vector.

        Returns:
            Dictionary with unit cell dimensions, materials, and metal pixel bounding boxes.
        """
        matrix_8x4 = self.vector_to_matrix(pattern_vec)
        half_gap = self.diode_gap / 2.0

        substrate_bounds = {
            "name": "Substrate",
            "material": f"Substrate_Er{self.substrate_er}",
            "er": self.substrate_er,
            "xmin": -self.half_x, "xmax": self.half_x,
            "ymin": 0.0, "ymax": self.total_y,
            "zmin": 0.0, "zmax": self.substrate_h,
        }

        ground_bounds = {
            "name": "Ground",
            "material": "Copper (annealed)",
            "xmin": -self.half_x, "xmax": self.half_x,
            "ymin": 0.0, "ymax": self.total_y,
            "zmin": -self.copper_thickness, "zmax": 0.0,
        }

        pixels = []
        zmin_pixel = self.substrate_h
        zmax_pixel = self.substrate_h + self.copper_thickness

        for r in range(self.grid_rows):
            ymin = r * self.pixel_size_y
            ymax = (r + 1) * self.pixel_size_y

            for c in range(self.grid_cols):
                if matrix_8x4[r, c] == 1:
                    # Left symmetric side
                    xmin_left = -(c + 1) * self.pixel_size_x - half_gap
                    xmax_left = -c * self.pixel_size_x - half_gap
                    pixels.append({
                        "name": f"pixel_{r}_{c}_Left",
                        "side": "Left",
                        "row": r, "col": c,
                        "material": "Copper (annealed)",
                        "xmin": xmin_left, "xmax": xmax_left,
                        "ymin": ymin, "ymax": ymax,
                        "zmin": zmin_pixel, "zmax": zmax_pixel,
                    })

                    # Right symmetric side (mirrored along y-axis)
                    xmin_right = c * self.pixel_size_x + half_gap
                    xmax_right = (c + 1) * self.pixel_size_x + half_gap
                    pixels.append({
                        "name": f"pixel_{r}_{c}_Right",
                        "side": "Right",
                        "row": r, "col": c,
                        "material": "Copper (annealed)",
                        "xmin": xmin_right, "xmax": xmax_right,
                        "ymin": ymin, "ymax": ymax,
                        "zmin": zmin_pixel, "zmax": zmax_pixel,
                    })

        return {
            "substrate": substrate_bounds,
            "ground": ground_bounds,
            "pixels": pixels,
            "num_active_pixels": len(pixels),
            "diode_gap": self.diode_gap,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "matrix_8x4": matrix_8x4,
            "matrix_8x8": self.matrix_to_full_symmetric(matrix_8x4),
        }


def plot_ris_pattern(
    pattern_vec: np.ndarray,
    title: str = "RIS Unit Cell Topological Pattern",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots the 32-bit binary RIS pattern as an 8x4 half-grid and an 8x8 full y-axis symmetric unit cell layout.

    Args:
        pattern_vec: (32,) binary pattern array (0 or 1).
        title: Figure title.
        save_path: Optional file path to save the generated figure.

    Returns:
        Matplotlib Figure object.
    """
    translator = PatternTranslator()
    matrix_8x4 = translator.vector_to_matrix(pattern_vec)
    matrix_8x8 = translator.matrix_to_full_symmetric(matrix_8x4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={'width_ratios': [1, 2]})

    # 1. 8x4 Half Pattern
    im1 = ax1.imshow(matrix_8x4, cmap="copper", origin="upper")
    ax1.set_title("8x4 Coded Half-Pattern", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Column (0 to 3)")
    ax1.set_ylabel("Row (0 to 7)")
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(8))
    ax1.grid(True, color="gray", alpha=0.3)

    # 2. 8x8 Full Symmetric Unit Cell
    im2 = ax2.imshow(matrix_8x8, cmap="copper", origin="upper")
    ax2.axvline(3.5, color="cyan", linestyle="--", linewidth=2.5, label="PIN Diode Gap (0.3mm)")
    ax2.set_title("Full 8x8 Symmetric RIS Unit Cell", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Symmetric Layout Across Y-Axis")
    ax2.set_xticks(range(8))
    ax2.set_yticks(range(8))
    ax2.grid(True, color="gray", alpha=0.3)
    ax2.legend(loc="upper right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
