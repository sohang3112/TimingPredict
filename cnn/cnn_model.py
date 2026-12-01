#!/usr/bin/env python3
"""Small masked depthwise-separable 1-D CNN for endpoint arrival prediction."""

from __future__ import annotations

import argparse

import torch
from torch import nn


class MaskedResidualBlock(nn.Module):
    """A residual temporal block that never lets padding affect valid tokens."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd for length-preserving residual blocks")
        self.depthwise = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.pointwise = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # values: [batch, length, channels], mask: [batch, length]
        residual = values
        x = self.depthwise(values.transpose(1, 2)).transpose(1, 2)
        x = self.pointwise(x.transpose(1, 2)).transpose(1, 2)
        x = self.activation(self.norm(x))
        return (residual + x) * mask.unsqueeze(-1)


class EndpointCNN(nn.Module):
    """V0 arrival-time regressor for ``endpoint-cone-v0`` cache tensors."""

    def __init__(self, input_features: int = 31, channels: int = 32, blocks: int = 2, outputs: int = 4) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("at least one convolution block is required")
        self.input_features = input_features
        self.outputs = outputs
        self.input_projection = nn.Linear(input_features, channels)
        self.blocks = nn.ModuleList(MaskedResidualBlock(channels) for _ in range(blocks))
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, outputs))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.input_features:
            raise ValueError(f"features must be [batch, length, {self.input_features}]")
        if mask.dtype != torch.bool or mask.shape != features.shape[:2]:
            raise ValueError("mask must be bool [batch, length]")
        if not torch.all(mask.any(dim=1)):
            raise ValueError("every sample needs at least one valid token")
        x = self.input_projection(features) * mask.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, mask)
        weights = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return self.head(pooled)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    args = parser.parse_args()
    model = EndpointCNN(channels=args.channels, blocks=args.blocks)
    print(f"EndpointCNN parameters={parameter_count(model)} fp32_bytes={parameter_count(model) * 4}")
    print(model)


if __name__ == "__main__":
    main()
