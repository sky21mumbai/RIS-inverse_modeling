"""
Import Verification and Architecture Integrity Check Script.
Tests all package imports, model instantiations, tensor shapes, and forward pass flows.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np

def verify_all():
    print("=" * 60)
    print("VERIFYING RIS INVERSE DESIGN REPOSITORY IMPORTS & ARCHITECTURE")
    print("=" * 60)

    # 1. Verify Data Loaders
    print("\n[1/6] Testing Data Loader module...")
    from data.dataloader import RISDataset, create_dataloaders
    print("  ✓ RISDataset and create_dataloaders imported successfully.")

    # 2. Verify Forward Model
    print("\n[2/6] Testing Forward Predictor MLP...")
    from models.forward_model.mlp import ForwardMLP
    from models.forward_model.train import ForwardModelTrainer
    from models.forward_model.inference import ForwardPredictor

    dummy_pattern = torch.randn(4, 32)
    forward_model = ForwardMLP(input_dim=32, output_dim=402)
    dummy_s11_pred = forward_model(dummy_pattern)
    assert dummy_s11_pred.shape == (4, 402), f"Forward MLP output shape mismatch: {dummy_s11_pred.shape}"
    print(f"  ✓ ForwardMLP input (4, 32) -> output {dummy_s11_pred.shape} verified.")

    # 3. Verify Gumbel-Sinkhorn Operator
    print("\n[3/6] Testing Gumbel-Sinkhorn Discretization Operator...")
    from models.gumbel_sinkhorn.operator import GumbelSinkhornOperator

    gs_operator = GumbelSinkhornOperator(matrix_dim=32, num_ones=16, num_zeros=16, n_iters=20)
    dummy_decoder_out = torch.randn(4, 1024)
    discrete_pattern = gs_operator(dummy_decoder_out, hard=True)
    assert discrete_pattern.shape == (4, 32), f"Gumbel-Sinkhorn output shape mismatch: {discrete_pattern.shape}"
    print(f"  ✓ GumbelSinkhorn input (4, 1024) -> binary pattern {discrete_pattern.shape} verified.")

    # 4. Verify CVAE Model
    print("\n[4/6] Testing CVAE Generative Model...")
    from models.cvae.encoder import CVAEEncoder
    from models.cvae.decoder import CVAEDecoder
    from models.cvae.cvae import RIS_CVAE
    from models.cvae.train import CVAETrainer

    cvae = RIS_CVAE(pattern_dim=32, s11_dim=402, latent_dim=64)
    dummy_s11 = torch.randn(4, 402)
    recon_pat, mu, log_var, raw_dec = cvae(dummy_pattern, dummy_s11)
    assert recon_pat.shape == (4, 32), f"CVAE recon shape mismatch: {recon_pat.shape}"
    assert mu.shape == (4, 64), f"CVAE mu shape mismatch: {mu.shape}"
    print(f"  ✓ CVAE forward pass (434-dim input -> 64-dim latent -> 1024-dim decoder -> 32-dim pattern) verified.")

    sampled_candidates = cvae.sample(s11_target=dummy_s11[0], num_samples=10, hard=True)
    assert sampled_candidates.shape == (10, 32), f"CVAE sampling shape mismatch: {sampled_candidates.shape}"
    print(f"  ✓ CVAE candidate sampling (1 target -> 10 candidates of shape {sampled_candidates.shape}) verified.")

    # 5. Verify CST Simulation Automation Modules
    print("\n[5/6] Testing CST Simulation Modules...")
    from cst_simulation.generate_pattern import PatternTranslator
    from cst_simulation.create_unit_cell import UnitCellGeometryBuilder
    from cst_simulation.run_simulation import CSTSimulationEngine
    from cst_simulation.extract_s_parameter import SParameterExtractor

    translator = PatternTranslator()
    vec = np.ones(32, dtype=np.uint8)
    coords = translator.get_metal_brick_coordinates(vec)
    assert len(coords) == 64, f"Expected 64 metal bricks (32*2 symmetric), got {len(coords)}"

    builder = UnitCellGeometryBuilder(translator)
    vba_code = builder.generate_vba_macro(vec, macro_path=None)
    assert "Sub Main()" in vba_code and "Ground" in vba_code
    print("  ✓ CST pattern translator, geometry builder, and VBA macro generator verified.")

    # 6. Verify Inverse Design & Utils
    print("\n[6/6] Testing Inverse Design & Utility Modules...")
    from inverse_design.generate_candidates import CandidateGenerator
    from inverse_design.rank_candidates import CandidateRanker
    from inverse_design.validate_design import DesignValidator
    from utils.losses import CVAELoss, PhysicsInformedMSELoss
    from utils.metrics import compute_s11_metrics, compute_topology_similarity
    from utils.visualization import plot_ris_topology, plot_s11_comparison
    from utils.seed import set_seed

    set_seed(42)
    metrics = compute_s11_metrics(dummy_s11[0].numpy(), dummy_s11[1].numpy())
    assert "mse" in metrics and "real_mse" in metrics
    print("  ✓ Loss functions, metrics, visualization, seed manager, and candidate ranker verified.")

    print("\n" + "=" * 60)
    print("ALL MODULES, CLASSES, AND FORWARD PASS TENSORS VERIFIED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    verify_all()
