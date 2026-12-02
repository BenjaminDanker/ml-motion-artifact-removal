"""Bidirectional LSTM for sequence denoising."""

import torch
from torch import nn


class BidirectionalLSTM(nn.Module):
    """Predict and subtract an artifact at each sample."""

    def __init__(
        self, hidden_size: int = 64, num_layers: int = 2, input_channels: int = 1,
        output_channels: int = 1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden_size, output_channels)

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False
    ) -> torch.Tensor:
        if inputs.ndim == 2:
            primary, sequence = inputs, inputs.unsqueeze(-1)
        else:
            primary = inputs[:, :self.head.out_features]
            sequence = inputs.transpose(1, 2)
            if self.head.out_features == 1:
                primary = primary[:, 0]
        features, _ = self.lstm(sequence)
        artifact = self.head(features)
        if self.head.out_features == 1:
            artifact = artifact.squeeze(-1)
        else:
            artifact = artifact.transpose(1, 2)
        return artifact if return_artifact else primary - artifact
