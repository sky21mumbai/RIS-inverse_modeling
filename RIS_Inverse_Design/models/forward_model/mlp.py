"""
Forward Electromagnetic Prediction Neural Network Architectures.

Includes:
  - Model_A: Paper Baseline MLP (Linear(32,256) -> ReLU -> Linear(256,512) -> ReLU -> Linear(512,512) -> ReLU -> Linear(512,402))
  - Model_B: Deep BatchNorm MLP (Linear(32,512) -> BatchNorm -> ReLU -> Linear(512,1024) -> BatchNorm -> ReLU -> Linear(1024,1024) -> ReLU -> Linear(1024,512) -> ReLU -> Linear(512,402))
  - Model_C: Residual MLP Network with skip connections across dense blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelA_Baseline(nn.Module):
    """
    Model A: Paper Baseline Multi-Layer Perceptron (Zhao et al. 2024).
    Linear(32, 256) -> ReLU -> Linear(256, 512) -> ReLU -> Linear(512, 512) -> ReLU -> Linear(512, 402)
    """

    def __init__(self, input_dim: int = 32, output_dim: int = 402, dropout: float = 0.0):
        super(ModelA_Baseline, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(512, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModelB_BatchNorm(nn.Module):
    """
    Model B: Deep BatchNorm Multi-Layer Perceptron.
    Linear(32, 512) -> BatchNorm -> ReLU -> Linear(512, 1024) -> BatchNorm -> ReLU -> Linear(1024, 1024) -> ReLU -> Linear(1024, 512) -> ReLU -> Linear(512, 402)
    """

    def __init__(self, input_dim: int = 32, output_dim: int = 402, dropout: float = 0.0):
        super(ModelB_BatchNorm, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Residual dense block with skip connection."""

    def __init__(self, dim: int):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out = self.relu(out + residual)
        return out


class ModelC_ResNet(nn.Module):
    """
    Model C: Residual MLP Network with skip connections.
    Linear(32, 512) -> ResBlock(512) -> ResBlock(512) -> ResBlock(512) -> Linear(512, 402)
    """

    def __init__(self, input_dim: int = 32, output_dim: int = 402, num_blocks: int = 3, hidden_dim: int = 512):
        super(ModelC_ResNet, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.output_layer(h)


# Alias ForwardMLP to ModelA_Baseline for backward compatibility
ForwardMLP = ModelA_Baseline


def get_forward_model(model_name: str = "model_a", input_dim: int = 32, output_dim: int = 402, dropout: float = 0.0) -> nn.Module:
    """
    Factory function to instantiate forward model variants.

    Args:
        model_name: 'model_a' (baseline), 'model_b' (batchnorm), or 'model_c' (resnet).
        input_dim: Input dimension (32).
        output_dim: Output dimension (402).
        dropout: Dropout rate.

    Returns:
        PyTorch nn.Module model instance.
    """
    name = model_name.lower().strip()
    if name in ["model_a", "baseline", "mlp"]:
        return ModelA_Baseline(input_dim=input_dim, output_dim=output_dim, dropout=dropout)
    elif name in ["model_b", "batchnorm"]:
        return ModelB_BatchNorm(input_dim=input_dim, output_dim=output_dim, dropout=dropout)
    elif name in ["model_c", "resnet", "residual"]:
        return ModelC_ResNet(input_dim=input_dim, output_dim=output_dim, num_blocks=3, hidden_dim=512)
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from 'model_a', 'model_b', or 'model_c'.")
