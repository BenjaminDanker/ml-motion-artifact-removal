"""Transformer layers for the U-Net bottleneck."""

from math import log

import torch
from torch import nn

from methods.unet.model import ResidualUNet


def transformer_encoder(width: int) -> nn.TransformerEncoder:
    """Build two pre-norm layers with four attention heads."""
    layer = nn.TransformerEncoderLayer(
        d_model=width, nhead=4, dim_feedforward=4 * width, dropout=0.1,
        batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)


class TemporalAttentionUNet(ResidualUNet):
    """Attend along the downsampled time axis with sinusoidal positions."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__(widths)
        self.transformer = transformer_encoder(widths[-1])

    def attend(self, features: torch.Tensor) -> torch.Tensor:
        _, width, steps = features.shape
        positions = torch.arange(steps, device=features.device, dtype=torch.float32)
        frequencies = torch.exp(
            torch.arange(0, width, 2, device=features.device, dtype=torch.float32)
            * (-log(10000) / width)
        )
        angles = positions[:, None] * frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        tokens = features.transpose(1, 2) + encoding.to(features.dtype)
        return self.transformer(tokens).transpose(1, 2)
