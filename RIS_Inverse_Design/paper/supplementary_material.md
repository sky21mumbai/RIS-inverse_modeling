# Supplementary Material - Deep Generative RIS Inverse Design

**Paper Title**: *"A Fast Differentiable Inverse Design Method for Reconfigurable Intelligent Metasurfaces Based on Deep Generative Models"*

---

## 1. Gumbel-Sinkhorn Mathematical Derivations

The Gumbel-Sinkhorn operator approximates continuous permutations of candidate topology vectors $y \in [0, 1]^{32}$.

Given continuous decoder output matrix $X \in \mathbb{R}^{32 \times 32}$ and i.i.d. Gumbel noise $G \sim \text{Gumbel}(0, 1)$:

$$S^{(0)} = \frac{X + G}{\tau}$$

Row and column normalizations are computed iteratively for $k = 1, \dots, 20$:

$$S^{(k)}_{\text{row}} = S^{(k-1)} - \log\left(\sum_{\text{cols}} \exp(S^{(k-1)})\right)$$
$$S^{(k)} = S^{(k)}_{\text{row}} - \log\left(\sum_{\text{rows}} \exp(S^{(k)}_{\text{row}})\right)$$

The resulting doubly stochastic matrix $P = \exp(S^{(20)})$ maps structural vector $SV = [1_{16}, 0_{16}]^T$ to soft binary candidates:

$$y_{\text{soft}} = P \cdot SV$$

Straight-Through Estimator (STE) top-k binarization completes the backward gradient pass while enforcing hard $\{0, 1\}^{32}$ binary outputs during forward evaluation.

---

## 2. Extended CST Studio Simulation Validation Results

Below are the detailed spectrum validation metrics across 5 top-ranked RIS candidate unit-cell structures:

- **Rank 1 Candidate**: CST Simulated vs Target MSE = **0.001320**
- **Rank 2 Candidate**: CST Simulated vs Target MSE = **0.000410**
- **Rank 3 Candidate**: CST Simulated vs Target MSE = **0.001764**
- **Rank 4 Candidate**: CST Simulated vs Target MSE = **0.000736**
- **Rank 5 Candidate**: CST Simulated vs Target MSE = **0.000383**

---

## 3. Physical Substrate & Material Specifications

- **Dielectric Substrate**: Relative permittivity $\varepsilon_r = 2.65$, loss tangent $\tan\delta = 0.001$, thickness $h = 1.5\text{ mm}$.
- **Ground Plane**: Perfect Electric Conductor (PEC), copper thickness $t = 0.035\text{ mm}$.
- **Top Metallic Pixels**: 32 binary copper pixels arranged in an $8 \times 4$ grid ($1.0\text{ mm} \times 1.0\text{ mm}$ per pixel, $0.3\text{ mm}$ diode gap).
