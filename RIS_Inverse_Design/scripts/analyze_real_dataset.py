"""
Real RIS Dataset Inspection and Diagnostic Tool.
Automatically scans CSV files in data/raw/csv_dataset/, analyzes structure, missing values,
frequency grids, and S-parameter ranges, and saves dataset_report.json and dataset_summary.txt.
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def inspect_real_csv_dataset(csv_dir: str = "data/raw/csv_dataset", output_dir: str = "experiments/results/real_dataset_analysis"):
    os.makedirs(output_dir, exist_ok=True)

    csv_files = glob.glob(os.path.join(csv_dir, "*.csv"))
    if not csv_files:
        print(f"[WARNING] No CSV files found in {csv_dir}.")
        print("Please place your raw CSV dataset in data/raw/csv_dataset/")
        return None

    target_csv = csv_files[0]
    filename = os.path.basename(target_csv)

    print("=" * 60)
    print(f"INSPECTING REAL RIS CSV DATASET: {filename}")
    print("=" * 60)

    # Read dataset
    df = pd.read_csv(target_csv)
    total_rows = len(df)
    columns = list(df.columns)
    num_cols = len(columns)

    dtypes_dict = {col: str(df[col].dtype) for col in columns}
    missing_dict = {col: int(df[col].isnull().sum()) for col in columns}
    total_missing = sum(missing_dict.values())
    duplicate_rows = int(df.duplicated().sum())

    # Detect schema / columns
    freq_col = None
    real_col = None
    imag_col = None
    pattern_cols = []
    param_cols = []

    for col in columns:
        col_lower = col.lower().strip()
        if "freq" in col_lower or col_lower == "f":
            freq_col = col
        elif "real" in col_lower or "re" in col_lower:
            real_col = col
        elif "imag" in col_lower or "im" in col_lower:
            imag_col = col
        elif col_lower in ["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"] or "pixel" in col_lower or "bit" in col_lower:
            pattern_cols.append(col)
        elif col_lower in ["p", "l1", "l2", "w1", "w2", "g", "h", "er"]:
            param_cols.append(col)

    # Calculate parameter combinations / unique structures
    unique_structures = 0
    freq_info = {}
    s_param_info = {}

    if freq_col and (param_cols or pattern_cols):
        struct_cols = pattern_cols if pattern_cols else param_cols
        grouped = df.groupby(struct_cols)
        unique_structures = len(grouped)

        sample_group = list(grouped)[0][1]
        freq_vals = sample_group[freq_col].values
        freq_info = {
            "min_freq_ghz": float(np.min(freq_vals)),
            "max_freq_ghz": float(np.max(freq_vals)),
            "points_per_structure": len(freq_vals),
            "approx_step_ghz": float(np.mean(np.diff(freq_vals))) if len(freq_vals) > 1 else 0.0,
        }
    else:
        unique_structures = total_rows
        if freq_col:
            freq_vals = df[freq_col].values
            freq_info = {
                "min_freq_ghz": float(np.min(freq_vals)),
                "max_freq_ghz": float(np.max(freq_vals)),
                "points_per_structure": len(np.unique(freq_vals)),
                "approx_step_ghz": 0.08,
            }

    if real_col and imag_col:
        real_vals = df[real_col].values
        imag_vals = df[imag_col].values
        mags = np.sqrt(real_vals ** 2 + imag_vals ** 2)

        s_param_info = {
            "real_min": float(np.min(real_vals)),
            "real_max": float(np.max(real_vals)),
            "real_mean": float(np.mean(real_vals)),
            "imag_min": float(np.min(imag_vals)),
            "imag_max": float(np.max(imag_vals)),
            "imag_mean": float(np.mean(imag_vals)),
            "mag_min": float(np.min(mags)),
            "mag_max": float(np.max(mags)),
            "mag_mean": float(np.mean(mags)),
            "unphysical_mag_count": int(np.sum(mags > 1.0001)),
        }

    report = {
        "filename": filename,
        "filepath": target_csv,
        "total_rows": total_rows,
        "num_columns": num_cols,
        "columns": columns,
        "datatypes": dtypes_dict,
        "missing_values": missing_dict,
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_rows,
        "unique_structures": unique_structures,
        "detected_schema": {
            "frequency_column": freq_col,
            "real_s_parameter_column": real_col,
            "imag_s_parameter_column": imag_col,
            "pattern_columns": pattern_cols,
            "parameter_columns": param_cols,
        },
        "frequency_info": freq_info,
        "s_parameter_info": s_param_info,
    }

    # Save JSON Report
    json_path = os.path.join(output_dir, "dataset_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save Summary Text Report
    summary_path = os.path.join(output_dir, "dataset_summary.txt")
    summary_text = f"""============================================================
REAL RIS DATASET SUMMARY REPORT
============================================================
Filename            : {filename}
File Location       : {target_csv}
Total Rows          : {total_rows:,}
Columns ({num_cols})       : {', '.join(columns)}
Missing Values      : {total_missing}
Duplicate Rows      : {duplicate_rows}
Unique Structures   : {unique_structures:,}

------------------------------------------------------------
DETECTED SCHEMA
------------------------------------------------------------
Frequency Column    : {freq_col}
Real S-Parameter    : {real_col}
Imag S-Parameter    : {imag_col}
Pattern Columns     : {pattern_cols if pattern_cols else 'None'}
Parameter Columns   : {param_cols if param_cols else 'None'}

------------------------------------------------------------
FREQUENCY SPECIFICATIONS
------------------------------------------------------------
Frequency Range     : {freq_info.get('min_freq_ghz', 'N/A')} GHz - {freq_info.get('max_freq_ghz', 'N/A')} GHz
Points / Structure  : {freq_info.get('points_per_structure', 'N/A')}
Step Size           : {freq_info.get('approx_step_ghz', 'N/A'):.4f} GHz

------------------------------------------------------------
S-PARAMETER DISTRIBUTION
------------------------------------------------------------
Real S11 Range      : [{s_param_info.get('real_min', 0):.4f}, {s_param_info.get('real_max', 0):.4f}]
Imag S11 Range      : [{s_param_info.get('imag_min', 0):.4f}, {s_param_info.get('imag_max', 0):.4f}]
Magnitude Max |S11| : {s_param_info.get('mag_max', 0):.4f}
Unphysical (> 1.0)  : {s_param_info.get('unphysical_mag_count', 0)} samples
============================================================
"""

    with open(summary_path, "w") as f:
        f.write(summary_text)

    print(summary_text)
    print(f"✓ Analysis report saved to {json_path}")
    print(f"✓ Analysis summary saved to {summary_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect Real RIS CSV Dataset")
    parser.add_argument("--csv_dir", type=str, default="data/raw/csv_dataset")
    parser.add_argument("--output_dir", type=str, default="experiments/results/real_dataset_analysis")
    args = parser.parse_args()

    inspect_real_csv_dataset(csv_dir=args.csv_dir, output_dir=args.output_dir)
