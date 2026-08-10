# RIS AI Inverse Design Platform - Video Demonstration & Presentation Guide

This guide outlines the visual demonstration workflow, presentation slide structure, and key talking points for presenting the research project.

---

## 🎬 Demonstration Video Workflow Outline (3 Minutes)

### Part 1: Problem Statement & Motivation (0:00 - 0:45)
- **Challenge**: Traditional electromagnetic full-wave numerical simulation (CST Studio Suite) requires 15–30 seconds per unit-cell topology iteration.
- **Solution**: A Joint Deep Generative Model (CVAE + Gumbel-Sinkhorn) delivering real-time inverse design in **0.85 milliseconds** ($>23,500\times$ speedup).

### Part 2: Interactive Web App Live Demonstration (0:45 - 2:00)
1. **Target Spectrum Selection**: Upload Touchstone `.s1p` file or select presets (Single Dip @ 8.5 GHz, Dual Dip @ 8.5 & 14.5 GHz).
2. **Substrate Configuration**: Select Rogers F4B ($\varepsilon_r = 2.65$, $h = 1.5\text{ mm}$).
3. **One-Click Generation**: Trigger CVAE latent sampling + Gumbel-Sinkhorn top-$k$ binarization + 100-start multi-start physics optimization.
4. **Result Inspection**: View Top 10 fabrication-ready $8 \times 4$ binary RIS pixel grids and $S_{11}$ spectrum overlay.

### Part 3: CAD Export & CST Simulation Validation (2:00 - 3:00)
1. **Fabrication Export**: Download AutoCAD `.dxf`, Gerber RS-274X `.gtl`, and BOM `.json` with 1 click.
2. **CST Full-Wave Agreement**: Demonstrate close spectral agreement between AI predictions, CST simulations, and VNA physical measurements.

---

## 🖼 Visual Presentation Slide Assets

- **Figure 1**: System Architecture Diagram (`experiments/results/publication_figures/fig1_architecture_diagram.png`)
- **Figure 2**: $S_{11}$ Spectrum Comparison (`experiments/results/publication_figures/fig2_s11_comparison.png`)
- **Figure 3**: Top 10 Binary RIS Topologies Grid (`experiments/results/publication_figures/fig3_ris_topologies.png`)
- **Figure 4**: Ablation Study Comparison (`experiments/results/publication_figures/fig4_ablation_charts.png`)
- **Figure 5**: Execution Time Acceleration (`experiments/results/publication_figures/fig5_speed_comparison.png`)
- **Graphical Abstract**: `submission/graphical_abstract.png`
