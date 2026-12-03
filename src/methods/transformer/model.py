"""Patch embedding and artifact reconstruction for sequence transformers."""

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F

from methods.unet.attention import sinusoidal_positions


class PatchTransformer(nn.Module, ABC):
    """Predict an HbO and HbR artifact from overlapping time patches."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv1d(2, width, kernel_size=16, stride=8)
        self.head = nn.ConvTranspose1d(width, 2, kernel_size=16, stride=8)

    @abstractmethod
    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Transform the patch tokens before reconstruction."""

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False,
    ) -> torch.Tensor:
        channels, length = inputs.shape[-2:]
        kernel = self.patch_embedding.kernel_size[0]
        stride = self.patch_embedding.stride[0]
        span = max(length, kernel)
        padding = span - length + (kernel - span) % stride
        samples = inputs.reshape(-1, channels, length)
        padded = F.pad(samples, (0, padding), mode="replicate")
        tokens = self.patch_embedding(padded).transpose(1, 2)
        features = self.encode(tokens).transpose(1, 2)
        artifact = self.head(features)[..., :length].reshape_as(inputs)
        return artifact if return_artifact else inputs - artifact


class PatchEncoder(PatchTransformer):
    """Encode time patches bidirectionally with sinusoidal positions."""

    def __init__(self) -> None:
        width = 128
        super().__init__(width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=512, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=6, enable_nested_tensor=False,
        )

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = sinusoidal_positions(tokens.shape[1], tokens.shape[2], tokens)
        return self.encoder(tokens + positions)
