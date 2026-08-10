"""
Real RIS Dataset Visualization Script.
Loads processed dataset patterns.npy and responses.npy and saves 6 diagnostic figures
into experiments/results/real_dataset_analysis/.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.generate_pattern import PatternTranslator


def visualize_real_dataset(data_dir: str = "data/processed", output_dir: str = "experiments/results/real_dataset_analysis"):
    os.makedirs(output_dir, exist_ok=True)

    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")
    metadata_path = os.path.join(data_dir, "metadata.json")

    if not os.path.exists(patterns_path) or not os.path.exists(responses_path):
        raise FileNotFoundError(f"Processed dataset not found in {data_dir}. Run CSV conversion first.")

    patterns = np.load(patterns_path)
    responses = np.load(responses_path)

    freq_start, freq_end = 4.0, 20.0
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            meta = json.load(f)
            freq_range = meta.get("frequency_range_ghz", [4.0, 20.0])
            freq_start, freq_end = freq_range[0], freq_range[1]

    freq_grid = np.linspace(freq_start, freq_end, 201)
    translator = PatternTranslator()

    print("=" * 60)
    print("GENERATING REAL DATASET DIAGNOSTIC PLOTS")
    print(f"  Patterns : {patterns.shape}")
    print(f"  Responses: {responses.shape}")
    print("=" * 60)

    # 1. RIS Topology Examples
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i < len(patterns):
            pat_8x4 = translator.vector_to_matrix(patterns[i])
            pat_8x8 = translator.matrix_to_full_symmetric(pat_8x4)
            ax.imshow(pat_8x8, cmap="copper", origin="upper")
            ax.axvline(3.5, color="cyan", linestyle="--", linewidth=1.5)
            ax.set_title(f"RIS Sample #{i+1}", fontsize=10, fontweight="bold")
            ax.set_axis_off()
    fig.suptitle("Real RIS Unit Cell Topologies (8x8 Symmetric Grid)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "topologies_examples.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 1. Saved RIS topology examples: topologies_examples.png")

    # 2. Pixel Activation Probability
    pixel_means = np.mean(patterns, axis=0)
    overall_density = np.mean(patterns)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(1, 33), pixel_means, color="teal", alpha=0.8, edgecolor="black")
    ax.axhline(overall_density, color="red", linestyle="--", linewidth=2, label=f"Mean Metal Density ({overall_density:.3f})")
    ax.set_xlabel("Pixel Index (1 to 32)")
    ax.set_ylabel("Activation Probability (Metal=1)")
    ax.set_title("Binary Pixel Activation Probability Distribution", fontsize=12, fontweight="bold")
    ax.set_xticks(range(1, 33))
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pixel_activation_probability.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 2. Saved pixel activation probability: pixel_activation_probability.png")

    # 3. Real S11 Curves
    fig, ax = plt.subplots(figsize=(9, 5))
    num_overlay = min(50, len(responses))
    for i in range(num_overlay):
        ax.plot(freq_grid, responses[i, :201], color="tab:blue", alpha=0.25, linewidth=1.2)
    ax.plot(freq_grid, np.mean(responses[:, :201], axis=0), color="navy", linewidth=2.5, label="Mean Real(S11)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Real(S11)")
    ax.set_title(f"Real Part S11 EM Response Overlay ({num_overlay} Curves)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "real_s11_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 3. Saved Real S11 curves: real_s11_curves.png")

    # 4. Imaginary S11 Curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(num_overlay):
        ax.plot(freq_grid, responses[i, 201:], color="tab:red", alpha=0.25, linewidth=1.2)
    ax.plot(freq_grid, np.mean(responses[:, 201:], axis=0), color="darkred", linewidth=2.5, label="Mean Imag(S11)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Imaginary(S11)")
    ax.set_title(f"Imaginary Part S11 EM Response Overlay ({num_overlay} Curves)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "imaginary_s11_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 4. Saved Imaginary S11 curves: imaginary_s11_curves.png")

    # 5. Magnitude Distribution (|S11|)
    mags = np.sqrt(responses[:, :201] ** 2 + responses[:, 201:] ** 2)
    max_mags = np.max(mags, axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    range_val = float(np.ptp(max_mags))
    if range_val > 1e-6:
        bins_arg = 20
    else:
        min_v = float(np.min(max_mags))
        bins_arg = np.array([min_v - 0.01, min_v + 0.01])

    ax.hist(max_mags, bins=bins_arg, color="purple", alpha=0.75, edgecolor="black")
    ax.axvline(1.0, color="red", linestyle="--", linewidth=2, label="Energy Conservation Max |S11|=1.0")
    ax.set_xlabel("Max Reflection Magnitude |S11|")
    ax.set_ylabel("Sample Count")
    ax.set_title("Reflection Magnitude Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "magnitude_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 5. Saved magnitude distribution: magnitude_distribution.png")

    # 6. Frequency Sampling Verification
    fig, ax = plt.subplots(figsize=(8, 4.5))
    freq_diffs = np.diff(freq_grid)
    ax.plot(freq_grid[:-1], freq_diffs, "go-", markersize=4, label="Frequency Step (GHz)")
    mean_step = float(np.mean(freq_diffs))
    ax.axhline(mean_step, color="black", linestyle="--", label=f"Mean Step ({mean_step:.4f} GHz)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Step Size (GHz)")
    ax.set_title(f"Frequency Sampling Verification ({len(freq_grid)} points)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "frequency_sampling_verification.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ 6. Saved frequency sampling verification: frequency_sampling_verification.png")

    print(f"\nAll 6 real dataset visualization plots saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Real RIS Dataset")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/real_dataset_analysis")
    args = parser.parse_args()

    visualize_real_dataset(data_dir=args.data_dir, output_dir=args.output_dir)
