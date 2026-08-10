"""
Forward Predictor Dataset Analysis Tool.
Analyzes topology uniqueness, duplicate count, response variance, and frequency-wise variance.
Saves analysis files and plots in experiments/results/forward_dataset_analysis/.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataloader import create_dataloaders


def analyze_forward_dataset(data_dir: str = "data/processed", output_dir: str = "experiments/results/forward_dataset_analysis"):
    os.makedirs(output_dir, exist_ok=True)

    patterns_path = os.path.join(data_dir, "patterns.npy")
    responses_path = os.path.join(data_dir, "responses.npy")

    if not os.path.exists(patterns_path) or not os.path.exists(responses_path):
        raise FileNotFoundError(f"Dataset files missing in {data_dir}. Run CSV conversion or prepare_dataset.py first.")

    patterns = np.load(patterns_path)
    responses = np.load(responses_path)
    num_samples = len(patterns)

    # Train / Val / Test split check (80% / 10% / 10%)
    train_len = int(num_samples * 0.8)
    val_len = int(num_samples * 0.1)
    test_len = num_samples - train_len - val_len

    # Duplicate patterns analysis
    unique_patterns, counts = np.unique(patterns, axis=0, return_counts=True)
    unique_count = len(unique_patterns)
    duplicate_count = num_samples - unique_count

    # Response variance analysis
    real_parts = responses[:, :201]
    imag_parts = responses[:, 201:]

    freq_grid = np.linspace(4.0, 20.0, 201)

    real_var_per_freq = np.var(real_parts, axis=0)
    imag_var_per_freq = np.var(imag_parts, axis=0)
    total_var_per_freq = real_var_per_freq + imag_var_per_freq

    mean_real_var = float(np.mean(real_var_per_freq))
    mean_imag_var = float(np.mean(imag_var_per_freq))
    overall_response_var = float(np.var(responses))

    report = {
        "num_samples": int(num_samples),
        "split_distribution": {
            "train_samples": train_len,
            "val_samples": val_len,
            "test_samples": test_len,
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "test_ratio": 0.1,
        },
        "topology_analysis": {
            "total_patterns": int(num_samples),
            "unique_patterns": int(unique_count),
            "duplicate_patterns": int(duplicate_count),
            "uniqueness_ratio": float(unique_count / num_samples),
        },
        "s11_variance_analysis": {
            "overall_response_variance": overall_response_var,
            "mean_real_variance": mean_real_var,
            "mean_imag_variance": mean_imag_var,
            "max_variance_freq_ghz": float(freq_grid[np.argmax(total_var_per_freq)]),
            "max_variance_value": float(np.max(total_var_per_freq)),
        },
    }

    # Save JSON report
    json_path = os.path.join(output_dir, "forward_dataset_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save Summary text
    summary_text = f"""============================================================
FORWARD PREDICTOR DATASET ANALYSIS REPORT
============================================================
Total Samples           : {num_samples:,}
Train / Val / Test Split: {train_len:,} / {val_len:,} / {test_len:,} (80% / 10% / 10%)

------------------------------------------------------------
TOPOLOGY UNIQUENESS
------------------------------------------------------------
Unique Topologies       : {unique_count:,} ({unique_count/num_samples*100:.2f}%)
Duplicate Topologies    : {duplicate_count:,} ({duplicate_count/num_samples*100:.2f}%)

------------------------------------------------------------
S11 RESPONSE VARIANCE
------------------------------------------------------------
Overall Response Var    : {overall_response_var:.6f}
Mean Real(S11) Variance : {mean_real_var:.6f}
Mean Imag(S11) Variance : {mean_imag_var:.6f}
Max Variance Frequency  : {freq_grid[np.argmax(total_var_per_freq)]:.2f} GHz (Var = {np.max(total_var_per_freq):.6f})
============================================================
"""
    summary_path = os.path.join(output_dir, "forward_dataset_summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary_text)

    # Frequency Variance Plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(freq_grid, real_var_per_freq, "b-", label="Real(S11) Variance", linewidth=2)
    ax.plot(freq_grid, imag_var_per_freq, "r-", label="Imag(S11) Variance", linewidth=2)
    ax.plot(freq_grid, total_var_per_freq, "k--", label="Total Variance", linewidth=2)

    ax.set_xlabel("Frequency (GHz)", fontsize=11)
    ax.set_ylabel("Variance Across Dataset", fontsize=11)
    ax.set_title("Frequency-Wise S11 Response Variance Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "frequency_variance_plot.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("=" * 60)
    print(summary_text)
    print(f"✓ Saved JSON report  : {json_path}")
    print(f"✓ Saved summary text : {summary_path}")
    print(f"✓ Saved variance plot: {plot_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Forward Dataset")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="experiments/results/forward_dataset_analysis")
    args = parser.parse_args()

    analyze_forward_dataset(data_dir=args.data_dir, output_dir=args.output_dir)
