# Reproduction Guide - RIS Metasurface Deep Generative Inverse Design

This package provides complete instructions and scripts to reproduce all research experiments, benchmark figures, baseline comparisons, and manuscript tables from the paper:

> *"A Fast Inverse Design Method for Reconfigurable Intelligent Metasurface Based on Generative Model"*

---

## 🚀 Quick Start Instructions

### 1. Environment Setup
```bash
conda env create -f reproducibility/environment.yml
conda activate ris_inverse_design
```

### 2. Master One-Click Reproduction
Run the master reproduction script to execute all 12 pipeline stages deterministically with `seed=42`:
```bash
chmod +x reproducibility/run_all_experiments.sh
./reproducibility/run_all_experiments.sh
```

### 3. Verify Metric Integrity
To verify saved model checkpoints and test set MSE errors:
```bash
python reproducibility/reproduce_results.py
```

---

## 📊 Expected Metric Targets

- **Forward Predictor MSE**: `< 0.001` (Target $<0.05$)
- **Binary Validity**: `100%` ($\{0, 1\}^{32}$)
- **Unique Candidate Ratio**: `> 80%`
- **Mean Top-1 Benchmark MSE**: `< 0.02`
- **CST Solver Speedup**: `> 20,000x`
