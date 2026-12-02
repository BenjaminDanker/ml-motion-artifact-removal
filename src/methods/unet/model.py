"""Residual one-dimensional U-Net for sequence denoising."""

import torch
from torch import nn
from torch.nn import functional as F


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
        nn.Conv1d(out_channels, out_channels, kernel_size=7, padding=3),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class ResidualUNet(nn.Module):
    """Predict and subtract an artifact, keeping the input length."""

    def __init__(
        self,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        input_channels: int = 1,
        output_channels: int = 1,
    ) -> None:
        super().__init__()
        encoder_widths = (input_channels, *widths[:-1])
        decoder_widths = widths[::-1]
        self.encoder = nn.ModuleList(
            _conv_block(in_width, width)
            for in_width, width in zip(encoder_widths[:-1], widths[:-1])
        )
        self.bottleneck = _conv_block(encoder_widths[-1], widths[-1])
        self.upsample = nn.ModuleList(
            nn.ConvTranspose1d(in_width, width, kernel_size=2, stride=2)
            for in_width, width in zip(decoder_widths, decoder_widths[1:])
        )
        self.decoder = nn.ModuleList(
            _conv_block(2 * width, width) for width in decoder_widths[1:]
        )
        self.head = nn.Conv1d(widths[0], output_channels, kernel_size=1)
        self.downsampling_factor = 2 ** (len(widths) - 1)

    def attend(self, features: torch.Tensor) -> torch.Tensor:
        """Transform bottleneck features before decoding."""
        return features

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False
    ) -> torch.Tensor:
        channels = inputs.unsqueeze(1) if inputs.ndim == 2 else inputs
        length = channels.shape[-1]
        batch_shape = channels.shape[:-2]
        padding = (-length) % self.downsampling_factor
        features = F.pad(channels.flatten(0, -3), (0, padding), mode="replicate")
        skips = []
        for block in self.encoder:
            features = block(features)
            skips.append(features)
            features = F.max_pool1d(features, 2)
        features = self.bottleneck(features)
        features = self.attend(
            features.reshape(*batch_shape, *features.shape[-2:])
        ).flatten(0, -3)
        for upsample, block, skip in zip(
            self.upsample, self.decoder, reversed(skips)
        ):
            features = block(torch.cat((upsample(features), skip), dim=1))
        artifact = self.head(features)[..., :length]
        artifact = artifact.reshape(*batch_shape, self.head.out_channels, length)
        primary = channels[..., :self.head.out_channels, :]
        if self.head.out_channels == 1:
            artifact, primary = artifact.squeeze(-2), primary.squeeze(-2)
        return artifact if return_artifact else primary - artifact
