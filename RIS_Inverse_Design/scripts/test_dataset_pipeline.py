"""
Comprehensive Dataset Pipeline Verification and Test Suite.

Verifies:
  1. Pattern generation & physical coordinate translation.
  2. CST simulator abstraction execution (mock mode & VBA macro generation).
  3. S11 extraction, frequency grid interpolation, and NaN checks.
  4. Dataset generation outputs, metadata.json, and array dimensions (N, 32) and (N, 402).
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cst_simulation.generate_pattern import PatternTranslator, plot_ris_pattern
from cst_simulation.run_simulation import CSTSimulator
from cst_simulation.extract_s_parameter import SParameterExtractor
from utils.seed import set_seed


def test_pipeline():
    set_seed(42)

    print("=" * 60)
    print("TESTING ELECTROMAGNETIC DATASET GENERATION PIPELINE")
    print("=" * 60)

    # -------------------------------------------------------------
    # Test 1: Pattern Generation & Geometry Mapping
    # -------------------------------------------------------------
    print("\n[TEST 1/4] RIS Pattern Generation & Coordinate Mapping...")
    translator = PatternTranslator()
    dummy_vec = np.array([1, 0] * 16, dtype=np.uint8)  # 32 pixels

    matrix_8x4 = translator.vector_to_matrix(dummy_vec)
    assert matrix_8x4.shape == (8, 4), f"Matrix 8x4 shape mismatch: {matrix_8x4.shape}"

    matrix_8x8 = translator.matrix_to_full_symmetric(matrix_8x4)
    assert matrix_8x8.shape == (8, 8), f"Matrix 8x8 shape mismatch: {matrix_8x8.shape}"
    # Verify y-axis mirror symmetry
    assert np.array_equal(matrix_8x8[:, :4], np.fliplr(matrix_8x8[:, 4:])), "Mirror symmetry along y-axis failed."

    geo_desc = translator.get_geometry_description(dummy_vec)
    assert "substrate" in geo_desc and "ground" in geo_desc and "pixels" in geo_desc
    assert geo_desc["substrate"]["er"] == 2.65

    # Test visualization plot
    pattern_plot_path = "experiments/results/pattern_examples/test_pattern.png"
    fig = plot_ris_pattern(dummy_vec, save_path=pattern_plot_path)
    assert os.path.exists(pattern_plot_path), f"Failed to save pattern plot to {pattern_plot_path}"
    print("  ✓ Pattern coordinate translation, y-axis symmetry, and plot_ris_pattern verified.")

    # -------------------------------------------------------------
    # Test 2: CST Simulator Abstraction (Mock & VBA Macro Generation)
    # -------------------------------------------------------------
    print("\n[TEST 2/4] CST Simulator Abstraction (Mock & Macro Generation)...")
    simulator_mock = CSTSimulator(mode="mock", freq_start=4.0, freq_end=20.0, freq_step=0.08)
    s11_mock, success = simulator_mock.run_solver(dummy_vec)

    assert success, "Mock solver execution failed."
    assert s11_mock.shape == (402,), f"Mock S11 shape mismatch: expected (402,), got {s11_mock.shape}"

    # Verify energy conservation (|S11| <= 1.0)
    mag_mock = np.sqrt(s11_mock[:201] ** 2 + s11_mock[201:] ** 2)
    assert np.all(mag_mock <= 1.0001), f"Energy conservation violated: max |S11| = {np.max(mag_mock):.4f}"

    # Test CST VBA Macro generation
    simulator_cst = CSTSimulator(mode="cst", freq_start=4.0, freq_end=20.0, freq_step=0.08)
    macro_path = "experiments/results/test_macro.mcr"
    s11_cst, cst_success = simulator_cst.run_solver(dummy_vec, macro_save_path=macro_path)
    assert os.path.exists(macro_path), "CST VBA macro file was not generated."
    print("  ✓ Mock S11 physical synthesis and CST VBA macro generation verified.")

    # -------------------------------------------------------------
    # Test 3: S-Parameter Extraction, Interpolation & Validation
    # -------------------------------------------------------------
    print("\n[TEST 3/4] S-Parameter Extraction & Grid Interpolation...")
    extractor = SParameterExtractor(start_freq=4.0, end_freq=20.0, step_freq=0.08)
    assert len(extractor.target_freq_grid) == 201, f"Expected 201 frequency points, got {len(extractor.target_freq_grid)}"

    # Simulate raw un-aligned Touchstone frequency data
    raw_f = np.linspace(3.5, 20.5, 100)  # Different grid and count
    raw_re = -0.5 * np.ones_like(raw_f)
    raw_im = 0.2 * np.ones_like(raw_f)

    interp_s11 = extractor.interpolate_and_validate(raw_f, raw_re, raw_im)
    assert interp_s11.shape == (402,), f"Extracted S11 shape mismatch: {interp_s11.shape}"
    assert not np.isnan(interp_s11).any(), "Extracted S11 contains NaN values."
    print("  ✓ Touchstone parser, 201-point grid interpolation, and NaN checks verified.")

    # -------------------------------------------------------------
    # Test 4: End-to-End Dataset Generation & Dimension Verification
    # -------------------------------------------------------------
    print("\n[TEST 4/4] Dataset Generation & Dimension Verification...")
    dataset_dir = "data/processed"
    num_test_samples = 50

    cmd = f"{sys.executable} scripts/prepare_dataset.py --num_samples {num_test_samples} --mode mock --output_dir {dataset_dir} --seed 42"
    res = os.system(cmd)
    assert res == 0, f"Dataset generation script failed with exit code {res}"

    patterns = np.load(os.path.join(dataset_dir, "patterns.npy"))
    responses = np.load(os.path.join(dataset_dir, "responses.npy"))
    metadata_path = os.path.join(dataset_dir, "metadata.json")

    assert patterns.shape == (num_test_samples, 32), f"Patterns shape mismatch: expected ({num_test_samples}, 32), got {patterns.shape}"
    assert responses.shape == (num_test_samples, 402), f"Responses shape mismatch: expected ({num_test_samples}, 402), got {responses.shape}"
    assert os.path.exists(metadata_path), "metadata.json missing."

    with open(metadata_path, "r") as f:
        meta = json.load(f)
        assert meta["num_samples"] == num_test_samples
        assert meta["s11_dim"] == 402
        assert meta["num_frequency_points"] == 201

    print(f"  ✓ Verified patterns shape: {patterns.shape}")
    print(f"  ✓ Verified responses shape: {responses.shape}")
    print(f"  ✓ Verified metadata.json: {metadata_path}")

    print("\n" + "=" * 60)
    print("ALL 4 DATASET PIPELINE VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()
