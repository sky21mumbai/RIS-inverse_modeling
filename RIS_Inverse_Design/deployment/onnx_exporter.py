"""
ONNX Exporter Module for Edge Hardware Deployment.

Exports PyTorch Forward Predictor and CVAE models to ONNX format.
"""

import os
import sys
from typing import Tuple
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.forward_model.mlp import ModelB_BatchNorm
from models.cvae.cvae import RIS_CVAE


def export_models_to_onnx(
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    output_dir: str = "deployment",
) -> Tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    # 1. Export Forward Predictor
    from models.forward_model.inference import ForwardPredictor
    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    forward_model = forward_predictor.model
    forward_model.eval()

    dummy_pat = torch.randn(1, 32, device=device)
    onnx_forward_path = os.path.join(output_dir, "forward_model.onnx")

    torch.onnx.export(
        forward_model,
        dummy_pat,
        onnx_forward_path,
        export_params=True,
        opset_version=14,
        input_names=["binary_pattern"],
        output_names=["predicted_s11"],
        dynamic_axes={"binary_pattern": {0: "batch_size"}, "predicted_s11": {0: "batch_size"}},
    )
    print(f"✓ Exported Forward Predictor ONNX: {onnx_forward_path}")

    # 2. Export CVAE Decoder
    cvae_model = RIS_CVAE(32, 402, 64).to(device)
    if os.path.exists(cvae_ckpt):
        cvae_model.load_state_dict(torch.load(cvae_ckpt, map_location=device), strict=False)
    cvae_model.eval()

    dummy_z = torch.randn(1, 64, device=device)
    dummy_c = torch.randn(1, 402, device=device)
    onnx_cvae_path = os.path.join(output_dir, "cvae_decoder.onnx")

    torch.onnx.export(
        cvae_model.decoder,
        (dummy_z, dummy_c),
        onnx_cvae_path,
        export_params=True,
        opset_version=14,
        input_names=["latent_z", "target_s11"],
        output_names=["continuous_topology"],
        dynamic_axes={"latent_z": {0: "batch_size"}, "target_s11": {0: "batch_size"}},
    )
    print(f"✓ Exported CVAE Decoder ONNX: {onnx_cvae_path}")

    return onnx_forward_path, onnx_cvae_path


if __name__ == "__main__":
    export_models_to_onnx()
