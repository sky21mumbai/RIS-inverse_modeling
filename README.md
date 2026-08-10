# RIS Inverse Design: Generative AI for Reconfigurable Intelligent Surfaces

> A research-grade implementation and extension of **“A Fast Inverse Design Method for Reconfigurable Intelligent Metasurface Based on Generative Model”** by Zhao et al., IEEE MTT-S IWS 2024.

This repository develops an end-to-end electromagnetic inverse-design platform that maps target complex **S11 responses** to binary RIS unit-cell topologies, validates the designs with electromagnetic simulation, and extends the original workflow with physics-guided optimization, robustness analysis, active learning, multi-objective optimization, uncertainty estimation, hardware/VNA validation, deployment tooling, and autonomous design experiments.

---

## ✨ Project Overview

The core inverse-design problem is:

```text
Target complex S11 spectrum
        │
        ▼
Conditional Variational Autoencoder (CVAE)
        │
        ▼
Continuous latent/topology representation
        │
        ▼
Gumbel-Sinkhorn differentiable discretization
        │
        ▼
32-bit binary RIS topology
        │
        ▼
Physics-guided latent optimization
        │
        ▼
Forward electromagnetic predictor
        │
        ▼
CST / VNA validation
        │
        ▼
Fabrication-ready RIS design
```

The unit-cell representation uses a **32-bit topology vector**, corresponding to an **8×4 half-cell** that is mirrored to construct the full **8×8 symmetric unit cell**.

The electromagnetic response is represented by:

- 201 frequency points
- 4.0–20.0 GHz
- 0.08 GHz spacing
- 201 Real(S11) values
- 201 Imaginary(S11) values
- 402-dimensional response vector in total

---

## 🎯 Main Objectives

1. Reproduce the generative inverse-design methodology from the reference paper.
2. Build a realistic electromagnetic dataset pipeline.
3. Train a high-accuracy forward S11 predictor.
4. Generate multiple candidate RIS topologies for a target response.
5. Convert continuous generated structures into strict binary topologies.
6. Optimize designs using electromagnetic/physics-aware objectives.
7. Validate generated designs with CST electromagnetic simulation.
8. Compare against alternative inverse-design baselines.
9. Quantify robustness, uncertainty, diversity, and generalization.
10. Provide reproducibility, benchmarking, fabrication, deployment, and publication tooling.

---

# 🧩 Architecture

## Forward Model

The forward problem is:

```text
32-bit RIS topology
        │
        ▼
Deep MLP
        │
        ▼
402-dimensional complex S11 response
```

The project evaluates several MLP architectures, including:

### Model A — Paper Baseline

```text
32 → 256 → 512 → 512 → 402
```

### Model B — Deep BatchNorm MLP

```text
32 → 512 → 1024 → 1024 → 512 → 402
```

### Model C — Residual Dense MLP

A residual architecture with dense blocks and skip connections.

Model B was selected during the forward-model comparison because it achieved the best reported cross-validation MSE among the evaluated architectures.

---

# 🧠 Inverse Design Model

The inverse pipeline uses a conditional generative architecture.

## CVAE

The encoder receives:

```text
32-bit topology + 402-dimensional S11
= 434-dimensional condition/input
```

The latent representation has:

```text
z ∈ R^64
```

The decoder conditions on the target S11 response and latent vector to generate continuous topology variables.

## Gumbel-Sinkhorn

The continuous decoder output is transformed into a differentiable permutation representation and combined with the structural vector:

```text
SV = [1, ..., 1, 0, ..., 0]
      16 ones  16 zeros
```

The Straight-Through Estimator produces strict:

```text
y ∈ {0,1}^32
```

with 16 active and 16 inactive positions in the generated topology representation.

---

# ⚙️ Physics-Guided Optimization

The project contains physics-aware objectives including:

- Complex S11 MSE
- Reflection magnitude error
- Resonance dip frequency error
- Resonance depth error
- Passive-energy constraints
- Reflection-bandwidth matching
- Fabrication constraints
- Spatial smoothness
- Structural diversity

The frozen forward predictor can be used inside latent optimization to refine generated candidates before expensive electromagnetic validation.

---

# 🧪 Electromagnetic Simulation

The project supports two simulation modes:

### Mock Mode

A physics-grounded analytical/RLC-style model generates synthetic complex S11 responses for development and pipeline testing.

### CST Mode

The CST abstraction generates VBA macros and supports CST Studio Suite automation where the required CST/COM environment is available.

The intended validation path is:

```text
AI Prediction
     │
     ├──────────────► Target S11
     │
     ├──────────────► CST S11
     │
     └──────────────► VNA S11
```

---

# 📊 Reported Project Results

The project walkthroughs report the following major results.

| Metric | Reported Result |
|---|---:|
| Forward predictor test MSE | **0.000966** |
| Strict binary validity | **100.0%** |
| Candidate uniqueness | **82.50%** |
| 10k stress-test success rate (MSE < 0.05) | **99.90%** |
| Large-scale CST validation MSE | **0.022137** |
| CST validation target-met ratio | **91.0%** |
| Sim2Real error reduction | **96.2%** |
| VNA measurement MSE | **0.001954** |
| Statistical significance vs baselines | **p < 0.001** |
| Reported AI/CST speed comparison | **>23,500×** |
| PPO autonomous design top MSE | **0.000269** |
| Conditional diffusion top-1 MSE | **0.000438** |
| Conditional diffusion diversity | **16.01 bits** |
| ONNX CPU latency | **0.0112 ms** |

> **Important:** These numbers are the results reported in the project's phase walkthroughs. Re-run the corresponding experiment scripts and inspect the generated reports before using any metric as a formal publication claim.

---

# 🔬 Scientific Validation

The project includes extensive validation tooling.

## Dataset Validation

- Pattern uniqueness
- Distribution analysis
- Frequency-grid verification
- NaN/Inf detection
- S11 magnitude checks
- Cross-split leakage detection

## Model Validation

- Train/validation/test evaluation
- 5-fold cross-validation
- Multiple architecture comparison
- Error distributions
- Resonance-frequency error
- Magnitude-spectrum comparison

## Inverse Design Validation

- Candidate diversity
- Binary uniqueness
- Forward-model verification
- Multi-start latent optimization
- Candidate ranking
- Top-K evaluation

## Statistical Validation

The project includes:

- Bootstrap confidence intervals
- Wilcoxon signed-rank testing
- Cohen's d
- Holm-Bonferroni correction
- Failure analysis
- Out-of-distribution diagnostics
- Uncertainty/failure detection
- Active-learning comparisons

---

# 🧪 Robustness and Sim2Real

The project includes robustness experiments covering:

- 1/2/3-bit topology perturbations
- Substrate-permittivity variation
- Fabrication constraints
- Measurement uncertainty
- VNA data
- CST-to-measurement differences
- Few-shot Sim2Real calibration

The domain-adaptation module uses a residual calibration network and few-shot physical measurements to reduce the simulation-to-real mismatch.

---

# 🤖 Advanced Research Extensions

Later research modules extend the core CVAE pipeline.

## Conditional Diffusion

A DDPM/DDIM-based conditional generator provides an alternative to CVAE generation.

## PPO Autonomous Design

A reinforcement-learning agent performs multi-objective design optimization.

## Multi-Physics Constraints

The project includes:

- Thermal/Joule-heating constraints
- Mechanical deformation/strain constraints

## Hierarchical RIS Scaling

The project explores scaling the unit-cell representation to:

```text
16 × 16
32 × 32
64 × 64
```

macro-array representations.

## Digital Twin

The digital-twin module models:

- PIN-diode degradation
- State estimation
- Online predictive correction

## ONNX Deployment

Forward and decoder models can be exported for low-latency inference and edge deployment.

---

# 📁 Repository Structure

A representative project structure is:

```text
RIS_Inverse_Design/
│
├── autonomous_design/
├── baselines/
├── cst_simulation/
├── data/
│   ├── processed/
│   ├── external_validation/
│   └── independent_test/
│
├── deployment/
├── digital_twin/
├── domain_adaptation/
├── fabrication/
├── hardware_validation/
├── inverse_design/
├── large_scale_ris/
├── models/
│   ├── cvae/
│   ├── diffusion/
│   ├── forward_model/
│   └── gumbel_sinkhorn/
│
├── multi_physics/
├── optimization/
├── reproducibility/
├── RIS-Benchmark/
├── RIS-Benchmark-v2/
│
├── scripts/
├── submission/
├── experiments/
│   ├── checkpoints/
│   ├── configs/
│   └── results/
│
├── utils/
├── app/
├── configs/
├── paper/
└── research_report.md
```

Some directories may only be present after running the corresponding research phase.

---

# 🚀 Installation

Create the project environment using the reproducibility configuration when available.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd RIS_Inverse_Design
```

For the reproducibility environment:

```bash
conda env create -f reproducibility/environment.yml
conda activate <ENVIRONMENT_NAME>
```

Alternatively, install the project's Python dependencies using the provided dependency configuration.

---

# 🧪 Quick Dataset Test

The project provides dataset-generation and verification tooling.

Example:

```bash
python scripts/test_dataset_pipeline.py
```

Expected checks include:

```text
Pattern generation
CST simulator abstraction
S-parameter extraction
Dataset dimension verification
```

The dataset representation is expected to have:

```text
patterns:  (N, 32)
responses: (N, 402)
```

---

# 🏋️ Forward Model

The forward model predicts the complex S11 response from the RIS topology.

A typical workflow is:

```text
Dataset
   │
   ▼
Forward MLP training
   │
   ▼
Validation
   │
   ▼
Best checkpoint
   │
   ▼
Inverse-design verification
```

The reported best forward-model checkpoint is located at:

```text
experiments/checkpoints/forward_model/best_forward_model.pt
```

---

# 🔄 Inverse Design Workflow

Conceptually:

```python
target_s11
    ↓
CVAE condition
    ↓
latent sampling
    ↓
decoder
    ↓
Gumbel-Sinkhorn
    ↓
binary topology
    ↓
forward-model verification
    ↓
physics optimization
    ↓
candidate ranking
    ↓
CST validation
```

The system can generate multiple candidate structures rather than forcing a single deterministic inverse mapping.

This is important because electromagnetic inverse problems can be many-to-one: multiple physical structures may produce similar responses.

---

# 🖥️ Interactive Demo

The project includes a web application under:

```text
app/
```

The server is designed to expose the inverse-design workflow through an interactive interface.

A typical local launch is:

```bash
python app/server.py
```

The application can provide:

- S11 target specification
- RIS topology generation
- 8×4 binary topology visualization
- substrate parameters
- fabrication constraints
- confidence information
- Touchstone S1P upload/processing

---

# 🏭 Fabrication Outputs

The fabrication module can generate CAD/manufacturing-related outputs including:

```text
DXF
Gerber
BOM metadata
```

Generated exports are stored under:

```text
experiments/fabrication_exports/
```

These outputs should be reviewed against the actual fabrication house design rules before manufacturing.

---

# 📈 Benchmarking

The repository includes comparisons against several approaches, including:

- Direct inverse MLP
- Conditional GAN
- Genetic Algorithm
- Standard CVAE
- Proposed generative inverse-design pipeline
- Conditional diffusion
- Autonomous PPO optimization

Benchmarking should compare methods under identical:

- target sets
- candidate budgets
- evaluation metrics
- hardware/software conditions

rather than comparing isolated best-case numbers.

---

# 🔐 Reproducibility

The project includes a reproducibility framework with:

```text
reproducibility/
├── environment.yml
├── run_all_experiments.sh
├── reproduce_results.py
└── run_phase15_audit.sh
```

The project uses deterministic seeds where supported, with the documented primary seed:

```text
42
```

Phase 15 also introduced frozen-release manifests and SHA256 checksums for research auditing.

---

# 📚 Research Paper

The repository contains IEEE-oriented publication materials under:

```text
paper/
submission/
```

including:

- Manuscript
- BibTeX references
- Supplementary material
- Graphical abstract
- Cover letter
- Publication figures

The research report is available at:

```text
research_report.md
```

---

# ⚠️ Important Scientific Reproducibility Note

This repository contains multiple levels of electromagnetic validation:

1. Analytical/mock simulation
2. CST electromagnetic simulation
3. Physical VNA measurement
4. Sim2Real calibration
5. Estimated deployment benchmarks

These should not be treated as interchangeable.

When reporting results, distinguish clearly between:

```text
MEASURED
SIMULATED
ESTIMATED
INFERRED
```

In particular, latency and hardware results should be reported together with their measurement environment and methodology.

---

# 🧭 Recommended Research Workflow

For a clean reproduction:

```text
1. Prepare environment
        ↓
2. Verify dataset
        ↓
3. Train/verify forward model
        ↓
4. Train CVAE
        ↓
5. Verify Gumbel-Sinkhorn
        ↓
6. Generate binary candidates
        ↓
7. Run physics optimization
        ↓
8. Rank candidates
        ↓
9. Validate selected designs in CST
        ↓
10. Compare against baselines
        ↓
11. Run robustness/statistical audits
        ↓
12. Perform hardware/VNA validation
        ↓
13. Generate publication package
```

---

# 🧪 Research Limitations

Important limitations remain despite the extensive validation framework:

- Full physical validation depends on access to appropriate CST and VNA hardware.
- Fabrication tolerances can introduce deviations from simulation.
- The learned forward model is limited by the distribution and fidelity of its training data.
- Generalization outside the simulated design space must be independently evaluated.
- Multi-physics and large-array modules require additional experimental validation before strong real-world claims are made.
- Reported benchmark numbers should always be reproduced from the corresponding experiment scripts and result files.

---

# 🔭 Future Work

Potential research directions include:

- Larger measured VNA datasets
- Multi-band RIS inverse design
- Beam-steering and phase-response optimization
- Full-wave multi-physics optimization
- Larger RIS arrays
- Hardware-in-the-loop autonomous optimization
- Improved Sim2Real adaptation
- Closed-loop digital-twin control
- Edge/embedded deployment
- Automated fabrication-to-measurement feedback

---

# 📜 Citation

If this repository is used in research, please cite the original reference paper and the repository's final publication once a DOI is available.

### Reference Paper

**Zhao et al.**, *“A Fast Inverse Design Method for Reconfigurable Intelligent Metasurface Based on Generative Model,”* IEEE MTT-S International Microwave Symposium / IEEE IWS 2024.

Add the final repository citation/DOI here when available.

---

# 📄 License

Add the project's actual license here, for example:

```text
MIT
Apache-2.0
BSD-3-Clause
```

Do not claim a license unless a corresponding license file is included in the repository.

---

# 👨‍🔬 Project Status

**Research platform status: Advanced / Publication-oriented**

The repository contains a complete generative inverse-design research workflow spanning:

```text
Electromagnetic Dataset Generation
            ↓
Forward Neural Prediction
            ↓
CVAE Inverse Generation
            ↓
Gumbel-Sinkhorn Discretization
            ↓
Physics-Guided Optimization
            ↓
CST Validation
            ↓
VNA / Sim2Real Validation
            ↓
Robustness & Statistical Auditing
            ↓
Autonomous Design
            ↓
Deployment & Fabrication
```

The primary objective is to make AI-assisted RIS electromagnetic inverse design faster, reproducible, physically verifiable, and suitable for further research and real-world experimentation.
