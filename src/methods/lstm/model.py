"""LSTM denoiser and checkpoint restoration."""

from math import isclose, isfinite
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import torch
from torch import nn

from config import InferenceConfig
from evaluation.inference import denoise_signals
from methods.base import Denoiser
from training.device import select_device
from training.normalization import Normalizer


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


class Checkpoint(TypedDict):
    """Saved weights, model settings, and training-data metadata."""

    model_state: dict[str, torch.Tensor]
    normalizer: dict[str, float]
    hidden_size: int
    window_size: int
    sampling_rate_hz: NotRequired[float]
    train_subjects: NotRequired[list[int]]


def load_checkpoint(path: Path, device: torch.device) -> Checkpoint:
    """Read a trained checkpoint, mapping its weights to the selected device."""
    return torch.load(path, map_location=device, weights_only=True)


def restore_denoiser(
    checkpoint: Checkpoint, device: torch.device
) -> tuple[LSTMDenoiser, Normalizer, int]:
    """Restore the model, input normalizer, and window size for inference."""
    model = LSTMDenoiser(checkpoint["hidden_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, Normalizer(**checkpoint["normalizer"]), checkpoint["window_size"]


class LoadedLSTM(Denoiser):
    """Apply the checkpoint's normalization and last-sample windowing."""

    def __init__(
        self,
        model: LSTMDenoiser,
        normalizer: Normalizer,
        window_size: int,
        sampling_rate_hz: float,
        batch_size: int,
        device: torch.device,
        train_subjects: tuple[int, ...] | None,
    ) -> None:
        self.model = model
        self.normalizer = normalizer
        self.window_size = window_size
        self.passthrough_samples = window_size - 1
        self.train_subjects = train_subjects
        self.sampling_rate_hz = sampling_rate_hz
        self.batch_size = batch_size
        self.device = str(device)
        self._device = device

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        return self.window_size

    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        if not isclose(sampling_rate_hz, self.sampling_rate_hz):
            raise ValueError(
                f"The checkpoint expects {self.sampling_rate_hz:g} Hz, "
                f"but the signals are sampled at {sampling_rate_hz:g} Hz."
            )
        scaled = denoise_signals(
            self.model,
            self.normalizer.transform(signals),
            self.window_size,
            self.batch_size,
            self._device,
            signal_seconds=signal_seconds,
        )
        denoised = self.normalizer.inverse_transform(scaled)
        prefix = self.window_size - 1
        denoised[:, :prefix] = signals[:, :prefix]
        return denoised


def load_denoiser(path: Path, version: str, config: InferenceConfig) -> Denoiser:
    """Restore a trained LSTM and check its saved sampling rate."""
    device = select_device(config.device)
    checkpoint = load_checkpoint(path, device)
    rate = checkpoint.get("sampling_rate_hz")
    if rate is None or not isfinite(rate) or rate <= 0:
        raise ValueError(
            f"Checkpoint at {path} is missing a valid sampling rate. "
            f"Please retrain with `uv run main.py train {version}`."
        )
    model, normalizer, window_size = restore_denoiser(checkpoint, device)
    train_subjects = checkpoint.get("train_subjects")
    return LoadedLSTM(
        model,
        normalizer,
        window_size,
        rate,
        config.inference_batch_size,
        device,
        None if train_subjects is None else tuple(train_subjects),
    )
