#!/bin/bash
# Master Phase 15 Scientific Audit & Reproduction Script
# Executes all 16 scientific audit tasks and saves outputs under experiments/results/final_scientific_audit/

set -e

echo "============================================================"
echo "STARTING MASTER PHASE 15 SCIENTIFIC AUDIT SUITE (SEED=42)"
echo "============================================================"

PYTHON_BIN="./venv/bin/python"

# 1. Generate Independent Test Population & Verify 0% Leakage
$PYTHON_BIN data/independent_test/generate_independent_set.py

# 2. Unified Generator Benchmark (CVAE vs Diffusion vs PPO vs Baselines)
$PYTHON_BIN scripts/run_unified_generator_benchmark.py --num_eval_targets 30

# 3. Latency Micro-Benchmarking (Batch sizes 1, 16, 64, 256)
$PYTHON_BIN scripts/run_latency_microbenchmark.py --num_warmup 50 --num_timed 200

# 4. CST & VNA Validation Matrix
$PYTHON_BIN scripts/run_cst_vna_validation_matrix.py --num_samples 30

# 5. Sim2Real Few-Shot Expansion (N_meas in {0, 5, 10, 20, 50, 100})
$PYTHON_BIN scripts/run_sim2real_expansion.py

# 6. Complete 10-Model Ablation Study Matrix
$PYTHON_BIN scripts/run_full_ablation_matrix.py --num_eval_targets 30

# 7. Rigorous Statistical Analysis & Holm-Bonferroni Hypothesis Audit
$PYTHON_BIN scripts/run_rigorous_statistical_audit.py --num_eval_samples 30

# 8. Failure Analysis & Error Diagnostics
$PYTHON_BIN scripts/run_failure_analysis.py

# 9. Uncertainty & Confidence Failure Prediction Validation
$PYTHON_BIN scripts/run_uncertainty_validation.py

# 10. Active Learning Controlled Loop Experiment
$PYTHON_BIN scripts/run_active_learning_loop.py

# 11. Comprehensive Data Leakage Audit
$PYTHON_BIN scripts/run_data_leakage_audit.py

# 12. Final Scientific Claim Audit & Rigor Mapping
$PYTHON_BIN scripts/run_claim_audit.py

# 13. Generate 12 Publication-Quality Figures (300 DPI)
$PYTHON_BIN scripts/generate_phase15_figures.py

echo "============================================================"
echo "MASTER PHASE 15 SCIENTIFIC AUDIT SUITE COMPLETED!"
echo "============================================================"
