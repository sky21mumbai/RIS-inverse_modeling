"""
Fast Forward Predictor Inference Engine.
Loads trained ForwardMLP checkpoint and evaluates predicted S11 EM response for given binary topologies.
"""

import os
from typing import Optional, Union, Dict, Any
import numpy as np
import torch

from .mlp import ForwardMLP


class ForwardPredictor:
    """
    Inference interface for ForwardMLP model.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model: Optional[ForwardMLP] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model is not None:
            self.model = model.to(self.device)
        else:
            checkpoint_path = checkpoint_path or "experiments/checkpoints/forward_model/best_forward_model.pt"
            from .mlp import get_forward_model, ModelA_Baseline, ModelB_BatchNorm, ModelC_ResNet

            if checkpoint_path and os.path.exists(checkpoint_path):
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                
                # Auto-detect architecture from state_dict keys
                keys = set(state_dict.keys())
                if "input_layer.0.weight" in keys or "blocks.0.fc1.weight" in keys:
                    self.model = ModelC_ResNet(32, 402).to(self.device)
                elif any("running_mean" in k for k in keys):
                    self.model = ModelB_BatchNorm(32, 402).to(self.device)
                else:
                    self.model = ModelA_Baseline(32, 402).to(self.device)

                self.model.load_state_dict(state_dict)
            else:
                self.model = ModelA_Baseline(32, 402).to(self.device)

        self.model.eval()

    def predict(self, patterns: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Predicts 402-dimensional S11 EM response for batch of binary patterns.

        Args:
            patterns: (N, 32) binary pattern array or PyTorch Tensor.

        Returns:
            (N, 402) numpy float32 array representing predicted complex S11.
        """
        if isinstance(patterns, np.ndarray):
            pats_tensor = torch.from_numpy(patterns.astype(np.float32)).to(self.device)
        else:
            pats_tensor = patterns.float().to(self.device)

        if pats_tensor.dim() == 1:
            pats_tensor = pats_tensor.unsqueeze(0)

        with torch.no_grad():
            raw_preds = self.model(pats_tensor).cpu().numpy()

        return raw_preds
