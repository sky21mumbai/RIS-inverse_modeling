"""
Visualization utilities for RIS Inverse Design.
Provides functions for plotting binary unit cell topologies, S11 spectra comparisons,
training curves, and latent space PCA/t-SNE projections.
"""

from typing import Optional, List
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def plot_ris_topology(
    pattern_vec: np.ndarray,
    title: str = "RIS Binary Topology (8x8 Symmetric)",
    save_path: Optional[str] = None,
):
    """
    Plots the 8x4 binary code as a mirrored 8x8 symmetric unit cell layout.

    Args:
        pattern_vec: (32,) binary pattern vector.
        title: Plot title.
        save_path: Destination image path.
    """
    pattern_vec = np.asarray(pattern_vec, dtype=np.uint8)
    grid_8x4 = pattern_vec.reshape((8, 4))
    grid_8x8 = np.hstack([grid_8x4, np.fliplr(grid_8x4)])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(grid_8x8, cmap="YlGnBu_r", origin="upper")
    ax.axvline(3.5, color="red", linestyle="--", linewidth=2, label="PIN Diode Gap (0.3mm)")

    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, color="gray", alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_s11_comparison(
    target_s11: np.ndarray,
    pred_s11: np.ndarray,
    sim_s11: Optional[np.ndarray] = None,
    freq_grid: Optional[np.ndarray] = None,
    title: str = "S11 Electromagnetic Response Comparison",
    save_path: Optional[str] = None,
):
    """
    Plots Real and Imaginary parts of S11 across 4 - 20 GHz.

    Args:
        target_s11: (402,) target S11.
        pred_s11: (402,) predicted S11.
        sim_s11: Optional (402,) CST simulated S11.
        freq_grid: Optional (201,) frequency axis.
        title: Plot title.
        save_path: Destination image path.
    """
    if freq_grid is None:
        freq_grid = np.linspace(4.0, 20.0, 201)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Real part
    ax1.plot(freq_grid, target_s11[:201], "b-", label="Target Real", linewidth=2)
    ax1.plot(freq_grid, pred_s11[:201], "r--", label="Pred Real", linewidth=2)
    if sim_s11 is not None:
        ax1.plot(freq_grid, sim_s11[:201], "g-.", label="Simu Real", linewidth=2)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Real(S11)")
    ax1.set_title("Real Part of S11")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Imaginary part
    ax2.plot(freq_grid, target_s11[201:], "b-", label="Target Imag", linewidth=2)
    ax2.plot(freq_grid, pred_s11[201:], "r--", label="Pred Imag", linewidth=2)
    if sim_s11 is not None:
        ax2.plot(freq_grid, sim_s11[201:], "g-.", label="Simu Imag", linewidth=2)
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Imag(S11)")
    ax2.set_title("Imaginary Part of S11")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    title: str = "Training and Validation Loss",
    save_path: Optional[str] = None,
):
    """Plots training vs validation loss curves over epochs."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, "b-", label="Training Loss")
    ax.plot(epochs, val_losses, "r-", label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_latent_space(
    z_means: np.ndarray,
    labels: Optional[np.ndarray] = None,
    method: str = "pca",
    save_path: Optional[str] = None,
):
    """Performs PCA or t-SNE projection of CVAE latent space."""
    if method.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=42)
    else:
        reducer = PCA(n_components=2)

    z_2d = reducer.fit_transform(z_means)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    scatter = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=labels, cmap="viridis", alpha=0.7, s=20)
    if labels is not None:
        fig.colorbar(scatter, ax=ax, label="Label / Feature")
    ax.set_title(f"CVAE Latent Space Visualization ({method.upper()})", fontweight="bold")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()
