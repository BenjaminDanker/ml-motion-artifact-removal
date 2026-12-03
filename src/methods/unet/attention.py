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

    def __init__(
        self,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        input_channels: int = 1,
        output_channels: int = 1,
    ) -> None:
        super().__init__(widths, input_channels, output_channels)
        self.input_channels = input_channels
        self.transformer = transformer_encoder(widths[-1])

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False
    ) -> torch.Tensor:
        if inputs.ndim == 2 and self.input_channels > 1:
            return super().forward(inputs[None], return_artifact=return_artifact)[0]
        return super().forward(inputs, return_artifact=return_artifact)

    def attend(self, features: torch.Tensor) -> torch.Tensor:
        _, width, steps = features.shape
        tokens = features.transpose(1, 2) + sinusoidal_positions(steps, width, features)
        return self.transformer(tokens).transpose(1, 2)


def sinusoidal_positions(
    steps: int, width: int, reference: torch.Tensor,
) -> torch.Tensor:
    """Compute sinusoidal position embeddings for any sequence length."""
    positions = torch.arange(steps, device=reference.device, dtype=torch.float32)
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=reference.device, dtype=torch.float32)
        * (-log(10000) / width)
    )
    angles = positions[:, None] * frequencies
    encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
    return encoding.to(reference.dtype)
