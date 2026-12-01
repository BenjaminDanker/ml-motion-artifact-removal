"""LSTM model that predicts the clean value at the end of a noisy window."""

import torch
from torch import nn


class LSTMDenoiser(nn.Module):
    """Predict the last clean sample from a univariate noisy window."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, noisy_windows: torch.Tensor) -> torch.Tensor:
        """(batch, window_size, 1) -> (batch,)"""
        lstm_output, _ = self.lstm(noisy_windows)
        last_step = lstm_output[:, -1, :]
        return self.output_layer(last_step).squeeze(-1)
