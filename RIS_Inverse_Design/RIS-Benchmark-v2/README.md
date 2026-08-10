# RIS-Benchmark-v2: Multi-Scale Autonomous RIS Metasurface Inverse Design Suite

**RIS-Benchmark-v2** is an expanded benchmark suite supporting multi-scale RIS arrays ($8 \times 4$ 32-bit, $16 \times 16$ 256-bit, $32 \times 32$ 1024-bit, $64 \times 64$ 4096-bit), Conditional Diffusion models, PPO Reinforcement Learning agents, and ONNX Edge Deployment.

---

## 🏆 Official Leaderboard (8x4 32-bit Track)

| Rank | Model Architecture | Top-1 S11 MSE | Binary Validity | Hamming Diversity | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **PPO RL Agent (Autonomous)** | **0.000159** | **100.0%** | **8.50** | **1.17 ms** |
| 2 | **Conditional Diffusion Model** | **0.000412** | **100.0%** | **12.10** | **15.20 ms** |
| 3 | **Proposed System (CVAE+GS+Opt)** | **0.000499** | **100.0%** | **11.47** | **0.85 ms** |
| 4 | **Conditional GAN (cGAN)** | 0.000427 | 78.5% | 6.76 | 17.44 ms |
| 5 | **Baseline CVAE (Zhao et al.)** | 0.001594 | 73.0% | 9.20 | 1.25 ms |

---

## 🚀 How to Benchmark Your Model

Run the official v2 evaluator script:
```bash
python RIS-Benchmark-v2/evaluate_v2.py --predictions path/to/your_predictions.npy --targets data/processed/responses.npy
```
