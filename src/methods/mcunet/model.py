"""Shared U-Net with bottleneck attention across channels."""

import torch

from methods.unet.attention import transformer_encoder
from methods.unet.model import ResidualUNet


class ChannelAttentionUNet(ResidualUNet):
    """Correct (runs, channels, chromophores, samples) inputs jointly."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__(widths, input_channels=2, output_channels=2)
        self.transformer = transformer_encoder(widths[-1])

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False,
    ) -> torch.Tensor:
        if inputs.ndim == 2:
            output = super().forward(
                inputs[None, None], return_artifact=return_artifact,
            )
            return output[0, 0]
        if inputs.ndim == 3:
            return super().forward(inputs[None], return_artifact=return_artifact)[0]
        return super().forward(inputs, return_artifact=return_artifact)

    def attend(self, features: torch.Tensor) -> torch.Tensor:
        runs, channels, width, steps = features.shape
        tokens = features.permute(0, 3, 1, 2).reshape(runs * steps, channels, width)
        attended = self.transformer(tokens).reshape(runs, steps, channels, width)
        return attended.permute(0, 2, 3, 1)
