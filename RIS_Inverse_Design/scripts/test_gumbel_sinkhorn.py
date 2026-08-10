"""
Unit Test Suite for Gumbel-Sinkhorn Differentiable Discretization Operator.

Verifies:
  1. Output tensor shape is (batch_size, 32).
  2. Values are strictly discrete binary {0.0, 1.0}.
  3. Equal 16 ones and 16 zeros distribution (doubly stochastic permutation constraint).
  4. End-to-end gradient flow during backpropagation.
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gumbel_sinkhorn.gumbel import GumbelSampler
from models.gumbel_sinkhorn.sinkhorn import SinkhornOperator
from models.gumbel_sinkhorn.temperature import TemperatureScheduler
from models.gumbel_sinkhorn.operator import GumbelSinkhornOperator


def test_gumbel_sinkhorn():
    print("=" * 60)
    print("TESTING GUMBEL-SINKHORN DIFFERENTIABLE DISCRETIZATION OPERATOR")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Device: {device}")

    # 1. Test Gumbel Sampler
    sampler = GumbelSampler()
    noise = sampler.sample_gumbel((4, 32, 32), device=device)
    assert noise.shape == (4, 32, 32), f"Gumbel noise shape mismatch: {noise.shape}"
    print("✓ TEST 1/5: GumbelSampler noise generation verified.")

    # 2. Test Sinkhorn Normalization
    sinkhorn = SinkhornOperator(n_iters=20)
    random_logits = torch.randn(4, 32, 32, device=device)
    p_matrix = sinkhorn(random_logits, temperature=1.0)
    assert p_matrix.shape == (4, 32, 32), f"Sinkhorn P matrix shape mismatch: {p_matrix.shape}"
    row_sums = torch.sum(p_matrix, dim=2)
    col_sums = torch.sum(p_matrix, dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-2), "Row sums not doubly stochastic"
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-2), "Column sums not doubly stochastic"
    print("✓ TEST 2/5: SinkhornOperator doubly stochastic normalization verified.")

    # 3. Test Temperature Scheduler
    scheduler = TemperatureScheduler(temp_init=1.0, temp_min=0.1, decay_rate=0.9)
    t1 = scheduler.get_temperature()
    t2 = scheduler.step()
    assert t1 == 1.0 and abs(t2 - 0.9) < 1e-5, "Temperature decay step mismatch"
    print("✓ TEST 3/5: TemperatureScheduler annealing verified.")

    # 4. Test GumbelSinkhornOperator Output & Binary Validity
    gs_op = GumbelSinkhornOperator(n_iters=20, num_ones=16, num_zeros=16).to(device)
    decoder_logits = torch.randn(10, 1024, device=device, requires_grad=True)

    binary_out = gs_op(decoder_logits, temperature=0.5, hard=True)
    assert binary_out.shape == (10, 32), f"Binary output shape mismatch: {binary_out.shape}"

    unique_vals = torch.unique(binary_out).detach().cpu().numpy()
    for val in unique_vals:
        assert np.isclose(val, 0.0) or np.isclose(val, 1.0), f"Unallowed non-binary value detected: {val}"

    # Verify each pattern has exactly 16 ones and 16 zeros
    ones_counts = torch.sum(binary_out, dim=1).detach().cpu().numpy()
    assert np.all(ones_counts == 16), f"Not all patterns have 16 ones: {ones_counts}"
    print("✓ TEST 4/5: Binary topology validity {0, 1}^32 and 16 ones constraint verified.")

    # 5. Test End-to-End Gradient Flow
    loss = torch.sum(binary_out ** 2)
    loss.backward()
    assert decoder_logits.grad is not None, "Gradient did not flow back to decoder logits!"
    assert torch.abs(torch.sum(decoder_logits.grad)) > 0, "Gradient is zero!"
    print("✓ TEST 5/5: End-to-end gradient backpropagation verified.")

    print("=" * 60)
    print("ALL 5 GUMBEL-SINKHORN UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_gumbel_sinkhorn()
