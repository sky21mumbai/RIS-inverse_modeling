"""
Dataset Quality Analysis and Visualization Script.
Loads dataset from data/processed/ and outputs 5 comprehensive quality plots into experiments/results/dataset_analysis/.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.generate_pattern import PatternTranslator


def analyze_dataset(data_dir: str = "data/processed", output_dir: str = "experiments/results/dataset_analysis"):
    os.makedirs(output_dir, exist_ok=True)

    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")
    metadata_path = os.path.join(data_dir, "metadata.json")

    if not os.path.exists(patterns_path) or not os.path.exists(responses_path):
        raise FileNotFoundError(f"Dataset files not found in {data_dir}. Run scripts/prepare_dataset.py first.")

    patterns = np.load(patterns_path)
    responses = np.load(responses_path)

    print("=" * 60)
    print("DATASET QUALITY ANALYSIS")
    print(f"  Patterns Shape : {patterns.shape}")
    print(f"  Responses Shape: {responses.shape}")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            meta = json.load(f)
            print(f"  Generation Mode: {meta.get('generation_mode')}")
    print("=" * 60)

    freq_grid = np.linspace(4.0, 20.0, 201)
    translator = PatternTranslator()

    # -------------------------------------------------------------
    # 1. RIS Topology Samples Grid
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i < len(patterns):
            pat_8x4 = translator.vector_to_matrix(patterns[i])
            pat_8x8 = translator.matrix_to_full_symmetric(pat_8x4)
            ax.imshow(pat_8x8, cmap="copper", origin="upper")
            ax.axvline(3.5, color="cyan", linestyle="--", linewidth=1.5)
            ax.set_title(f"Sample #{i+1}", fontsize=10, fontweight="bold")
            ax.set_axis_off()
    fig.suptitle("RIS Unit Cell Topology Samples (8x8 Symmetric Layout)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "topologies_grid.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 1. RIS topology samples: topologies_grid.png")

    # -------------------------------------------------------------
    # 2. Binary Pixel Metallization Distribution
    # -------------------------------------------------------------
    pixel_means = np.mean(patterns, axis=0)  # (32,)
    overall_density = np.mean(patterns)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(1, 33), pixel_means, color="teal", alpha=0.8, edgecolor="black")
    ax.axhline(overall_density, color="red", linestyle="--", linewidth=2, label=f"Mean Density ({overall_density:.3f})")
    ax.set_xlabel("Pixel Index (1 to 32)")
    ax.set_ylabel("Activation Probability (Metal=1)")
    ax.set_title("Binary Pixel Metallization Activation Distribution", fontsize=12, fontweight="bold")
    ax.set_xticks(range(1, 33))
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pixel_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 2. Binary pixel distribution: pixel_distribution.png")

    # -------------------------------------------------------------
    # 3. Real(S11) Spectral Overlay
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    num_overlay = min(50, len(responses))
    for i in range(num_overlay):
        ax.plot(freq_grid, responses[i, :201], color="tab:blue", alpha=0.25, linewidth=1.2)
    ax.plot(freq_grid, np.mean(responses[:, :201], axis=0), color="navy", linewidth=2.5, label="Mean Real(S11)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Real(S11)")
    ax.set_title(f"Real Part of S11 Spectrum ({num_overlay} Overlay Curves)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "s11_real_responses.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 3. S11 real responses: s11_real_responses.png")

    # -------------------------------------------------------------
    # 4. Imaginary(S11) Spectral Overlay
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(num_overlay):
        ax.plot(freq_grid, responses[i, 201:], color="tab:red", alpha=0.25, linewidth=1.2)
    ax.plot(freq_grid, np.mean(responses[:, 201:], axis=0), color="darkred", linewidth=2.5, label="Mean Imag(S11)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Imaginary(S11)")
    ax.set_title(f"Imaginary Part of S11 Spectrum ({num_overlay} Overlay Curves)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "s11_imag_responses.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 4. S11 imaginary responses: s11_imag_responses.png")

    # -------------------------------------------------------------
    # 5. Frequency Sampling & Magnitude Energy Conservation Verification
    # -------------------------------------------------------------
    mags = np.sqrt(responses[:, :201] ** 2 + responses[:, 201:] ** 2)
    max_mags = np.max(mags, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Frequency sampling step plot
    freq_diffs = np.diff(freq_grid)
    ax1.plot(freq_grid[:-1], freq_diffs, "go-", markersize=4, label="Delta Freq (GHz)")
    ax1.axhline(0.08, color="black", linestyle="--", label="Target Step (0.08 GHz)")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("Step Size (GHz)")
    ax1.set_title("201-Point Frequency Sampling Verification")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Passband magnitude distribution |S11| <= 1.0
    range_val = float(np.ptp(max_mags))
    if range_val > 1e-6:
        bins_arg = 20
    else:
        min_v = float(np.min(max_mags))
        bins_arg = np.array([min_v - 0.01, min_v + 0.01])
    ax2.hist(max_mags, bins=bins_arg, color="purple", alpha=0.7, edgecolor="black")
    ax2.axvline(1.0, color="red", linestyle="--", linewidth=2, label="Energy Conservation Max=1.0")
    ax2.set_xlabel("Max |S11| Reflection Magnitude")
    ax2.set_ylabel("Unit Cell Count")
    ax2.set_title("Reflection Magnitude Distribution (|S11| <= 1.0)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "frequency_verification.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 5. Frequency sampling verification: frequency_verification.png")

    print("\nDataset quality analysis completed! All plots saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Quality Analysis")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/dataset_analysis")
    args = parser.parse_args()

    analyze_dataset(data_dir=args.data_dir, output_dir=args.output_dir)
