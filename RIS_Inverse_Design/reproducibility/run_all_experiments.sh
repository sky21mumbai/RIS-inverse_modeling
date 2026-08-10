#!/bin/bash
# Master Reproducibility Script for RIS Inverse Design
# Executes all experiment pipelines deterministically using seed=42

set -e

echo "============================================================"
echo "STARTING FULL REPRODUCIBILITY EXPERIMENT SUITE (SEED=42)"
echo "============================================================"

PYTHON_BIN="./venv/bin/python"

# 1. Dataset Preprocessing & Analysis
$PYTHON_BIN scripts/analyze_real_dataset.py
$PYTHON_BIN scripts/analyze_forward_dataset.py

# 2. Forward Predictor Training & Cross Validation
$PYTHON_BIN scripts/compare_forward_models.py
$PYTHON_BIN scripts/eval_forward.py

# 3. CVAE Training & Evaluation
$PYTHON_BIN models/cvae/train.py
$PYTHON_BIN models/cvae/eval.py

# 4. Gumbel-Sinkhorn & Inverse Design
$PYTHON_BIN scripts/test_gumbel_sinkhorn.py
$PYTHON_BIN scripts/generate_final_design.py --num_candidates 1000 --top_k 10
$PYTHON_BIN scripts/run_final_cst_validation.py

# 5. Ablations, Benchmarks & Robustness
$PYTHON_BIN scripts/run_experiment.py --exp_name reproducibility_run
$PYTHON_BIN scripts/run_ablation_study.py
$PYTHON_BIN scripts/benchmark_large_scale.py --num_targets 100 --candidates_per_target 1000
$PYTHON_BIN scripts/run_baseline_comparison.py
$PYTHON_BIN scripts/run_robustness_analysis.py

# 6. Fabrication & Publications
$PYTHON_BIN scripts/export_fabrication_files.py
$PYTHON_BIN scripts/generate_publication_figures.py

echo "============================================================"
echo "FULL REPRODUCIBILITY SUITE COMPLETED SUCCESSFULLY!"
echo "============================================================"
