# RIS Inverse Design Platform - Final Reproducibility Release v2.0

This directory provides complete instructions and scripts to reproduce all research experiments, paper manuscript tables, hardware validation results, and benchmark comparisons.

---

## ⚡ One-Click Master Reproduction

Run the single master script to execute the complete end-to-end pipeline deterministically with `seed=42`:
```bash
chmod +x release_v2/reproduce_all.sh
./release_v2/reproduce_all.sh
```

---

## 📂 Core Dataset & Checkpoint Structure

- **Processed Dataset**: `data/processed/` (`patterns.npy`, `responses.npy`)
- **Independent Test Set**: `data/independent_test/` (1,000 disjoint samples)
- **Model Checkpoints**: `experiments/checkpoints/`
- **Scientific Audit**: `experiments/results/final_scientific_audit/`
- **REST API Server**: `deployment_release/app_api.py`

---

## 💻 Environment Installation

```bash
conda env create -f reproducibility/environment.yml
conda activate ris_inverse_design
pip install -r deployment_release/requirements.txt
```
