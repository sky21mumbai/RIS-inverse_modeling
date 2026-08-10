"""
Test Suite for Real RIS CSV Dataset Pipeline.

Verifies:
  1. Real CSV dataset loading & schema auto-detection.
  2. CSV to NumPy conversion (patterns.npy (N, 32) and responses.npy (N, 402)).
  3. S11Scaler fitting, transformation, and inverse transformation.
  4. PyTorch DataLoader tensor output shapes (batch, 32) and (batch, 402).
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.csv_converter import RISCSVConverter
from data.preprocessing import S11Scaler
from data.dataloader import RISDataset, create_dataloaders
from utils.seed import set_seed


def test_real_dataset_pipeline():
    set_seed(42)

    print("=" * 60)
    print("TESTING REAL RIS DATASET INTEGRATION PIPELINE")
    print("=" * 60)

    csv_path = "data/raw/csv_dataset/dataset.csv"

    # 1. Test CSV Load & Schema Detection
    print("\n[TEST 1/5] Testing CSV Load & Schema Auto-Detection...")
    assert os.path.exists(csv_path), f"CSV dataset not found at {csv_path}"

    converter = RISCSVConverter(target_start_freq=4.0, target_end_freq=20.0, target_step_freq=0.08)
    converter.load_csv(csv_path)
    schema = converter.detect_schema()

    assert schema["format_type"] in ["wide", "long"], f"Unknown schema format: {schema['format_type']}"
    print(f"  ✓ Auto-detected schema format: {schema['format_type'].upper()}")
    print(f"  ✓ Parametric columns: {schema['param_cols']}")
    print(f"  ✓ Frequency column : {schema['freq_col']}")
    print(f"  ✓ S11/S21 Real col : {schema['real_col']} | Imag col: {schema['imag_col']}")

    # 2. Test Pattern Extraction & Binarization
    print("\n[TEST 2/5] Testing Pattern & Response Extraction...")
    patterns = converter.extract_patterns()
    responses = converter.extract_responses()

    assert patterns.ndim == 2 and patterns.shape[1] == 32, f"Pattern shape mismatch: {patterns.shape}"
    assert responses.ndim == 2 and responses.shape[1] == 402, f"Response shape mismatch: {responses.shape}"
    print(f"  ✓ Extracted patterns shape: {patterns.shape} (uint8)")
    print(f"  ✓ Extracted responses shape: {responses.shape} (float32)")

    # 3. Test Data Validation & Saving
    print("\n[TEST 3/5] Testing Data Validation & NumPy Conversion...")
    pats_val, res_val = converter.validate_data()
    save_info = converter.save_processed_dataset(output_dir="data/processed")

    assert os.path.exists(save_info["patterns"]), "patterns.npy failed to save."
    assert os.path.exists(save_info["responses"]), "responses.npy failed to save."
    assert os.path.exists(save_info["metadata"]), "metadata.json failed to save."
    print(f"  ✓ Saved processed dataset to data/processed/")

    # 4. Test S11Scaler Normalization Pipeline
    print("\n[TEST 4/5] Testing S11Scaler Normalization Pipeline...")
    scaler = S11Scaler()
    scaled_res = scaler.fit_transform(res_val)
    unscaled_res = scaler.inverse_transform(scaled_res)

    assert scaled_res.shape == res_val.shape, f"Scaled shape mismatch: {scaled_res.shape}"
    assert np.allclose(res_val, unscaled_res, atol=1e-4), "Scaler inverse transform fidelity test failed."

    scaler_path = scaler.save_scaler()
    assert os.path.exists(scaler_path), f"Scaler file not saved to {scaler_path}"
    print("  ✓ S11Scaler fit, transform, inverse_transform, and joblib save verified.")

    # 5. Test PyTorch DataLoader Integration
    print("\n[TEST 5/5] Testing PyTorch DataLoader Integration...")
    batch_size = 64
    dataloaders = create_dataloaders(
        data_dir="data/processed",
        batch_size=batch_size,
        use_scaler=True,
        seed=42,
    )

    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]
    test_loader = dataloaders["test"]

    for patterns_batch, responses_batch in train_loader:
        assert patterns_batch.shape == torch.Size([batch_size, 32]), f"Train batch pattern shape mismatch: {patterns_batch.shape}"
        assert responses_batch.shape == torch.Size([batch_size, 402]), f"Train batch response shape mismatch: {responses_batch.shape}"
        print(f"  ✓ Train DataLoader batch: patterns {patterns_batch.shape}, responses {responses_batch.shape}")
        break

    for patterns_batch, responses_batch in val_loader:
        assert patterns_batch.dim() == 2 and patterns_batch.shape[1] == 32
        assert responses_batch.dim() == 2 and responses_batch.shape[1] == 402
        print(f"  ✓ Val DataLoader batch  : patterns {patterns_batch.shape}, responses {responses_batch.shape}")
        break

    print("\n" + "=" * 60)
    print("ALL 5 REAL DATASET INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_real_dataset_pipeline()
