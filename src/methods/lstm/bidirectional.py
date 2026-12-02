"""Bidirectional LSTM for sequence denoising."""

import torch
from torch import nn


class BidirectionalLSTM(nn.Module):
    """Predict and subtract an artifact at each sample."""

    def __init__(self, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden_size, 1)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        features, _ = self.lstm(noisy.unsqueeze(-1))
        return noisy - self.head(features).squeeze(-1)
