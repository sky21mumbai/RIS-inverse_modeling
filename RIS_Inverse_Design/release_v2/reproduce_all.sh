#!/bin/bash
# Master One-Click Reproduction Release v2.0
# Executes full end-to-end dataset preprocessing, model training, inverse design, CST/VNA validation, and Phase 16 benchmarking with seed=42

set -e

echo "============================================================"
echo "STARTING MASTER REPRODUCIBILITY RELEASE v2.0 (SEED=42)"
echo "============================================================"

PYTHON_BIN="./venv/bin/python"

# 1. Verification of Environment
$PYTHON_BIN reproducibility/reproduce_results.py

# 2. Hardware Validation & Live SCPI Interface
$PYTHON_BIN scripts/run_real_hardware_validation.py

# 3. Meta-Learning Sim2Real Domain Adaptation
$PYTHON_BIN scripts/run_meta_domain_adaptation.py

# 4. Bayesian Uncertainty-Aware PPO Optimization
$PYTHON_BIN scripts/run_uncertainty_design.py

# 5. Large Array Scaling Benchmark (up to 128x128 elements)
$PYTHON_BIN scripts/benchmark_large_array_scaling.py

# 6. Master Phase 15 Scientific Audit Suite
chmod +x reproducibility/run_phase15_audit.sh
./reproducibility/run_phase15_audit.sh

echo "============================================================"
echo "MASTER REPRODUCIBILITY RELEASE v2.0 COMPLETED SUCCESSFULLY!"
echo "============================================================"
