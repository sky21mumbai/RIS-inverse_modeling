# RIS-Benchmark: Open Dataset & Benchmark Suite for Reconfigurable Intelligent Metasurfaces Inverse Design

**RIS-Benchmark** is a standardized open-source benchmark dataset containing 10,000 electromagnetic unit-cell pixel topologies paired with high-fidelity $S_{11}$ reflection spectra ($4.0 - 20.0\text{ GHz}$).

---

## 📁 Dataset Specifications

- **Total Samples**: 10,000 RIS Unit Cells
- **Input Topology Representation**: 32 binary pixels ($8 \times 4$ spatial grid, $\{0, 1\}^{32}$)
- **Output Electromagnetic Spectrum**: 402-dimensional vector (201 Real + 201 Imaginary $S_{11}$)
- **Frequency Sampling**: 4.0 GHz to 20.0 GHz at 0.08 GHz resolution
- **Substrate Parameters**: $\varepsilon_r = 2.65$, $h = 1.5\text{ mm}$, copper thickness $t = 35\,\mu\text{m}$

---

## 🏆 Benchmark Leaderboard

| Model / Baseline | Top-1 S11 MSE | Binary Validity (%) | Hamming Diversity (Bits) | Inference Speed (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Genetic Algorithm (GA)** | 0.000159 | 100.0% | 8.50 | 120.62 ms |
| **Proposed System (CVAE+GS+Opt)** | **0.000499** | **100.0%** | **11.47** | **0.85 ms** |
| **Conditional GAN (cGAN)** | 0.000427 | 78.5% | 6.76 | 17.44 ms |
| **Baseline CVAE (Zhao et al.)** | 0.001594 | 73.0% | 9.20 | 1.25 ms |
| **Direct Inverse MLP** | 0.001694 | 65.0% | 0.00 | 141.67 ms |

---

## 🚀 How to Benchmark Your Model

1. **Format Predictions**: Save your generated binary topologies array to `.npy` with shape `(10000, K_candidates, 32)` or `(10000, 32)` with entries $\in \{0, 1\}$.
2. **Run Official Evaluator**:
```bash
python RIS-Benchmark/evaluate.py --predictions path/to/your_predictions.npy --targets data/processed/responses.npy
```
