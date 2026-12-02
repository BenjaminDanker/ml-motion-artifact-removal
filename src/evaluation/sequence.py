"""Restore sequence checkpoints and denoise rows of HbO."""

from __future__ import annotations

from collections.abc import Callable
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from config import InferenceConfig
from methods.base import Denoiser
from methods.sequence_inputs import (
    SequenceInputMode,
    input_signals,
    scale_inputs,
)
from training.device import select_device
from training.normalization import center_and_scale

if TYPE_CHECKING:
    from training.sequence import SequenceCheckpoint


class LoadedSequenceDenoiser(Denoiser):
    """Denoise signals in one pass or in overlapping training-size windows."""

    def __init__(
        self,
        model: nn.Module,
        scale: float,
        sampling_rate_hz: float,
        device: torch.device,
        train_subjects: tuple[int, ...] | None,
        *,
        input_mode: SequenceInputMode = "noisy",
        window_length: int | None = None,
    ) -> None:
        self.model = model.eval()
        self.scale = scale
        self.sampling_rate_hz = sampling_rate_hz
        self.device = str(device)
        self._device = device
        self.train_subjects = train_subjects
        self.input_mode = input_mode
        self.window_length = window_length

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        return isclose(sampling_rate_hz, self.sampling_rate_hz)

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        # TDDR-based inputs would otherwise reach the network uncorrected.
        if self.input_mode == "noisy":
            return 1
        from methods.tddr.batch import MINIMUM_SAMPLES

        return MINIMUM_SAMPLES

    def _windowed_artifact(
        self, primary: np.ndarray, auxiliary: np.ndarray | None, length: int
    ) -> np.ndarray:
        """Blend artifact estimates in the network's scaled units."""
        last = primary.shape[-1] - length
        starts = list(range(0, last + 1, max(1, length // 2)))
        if starts[-1] != last:
            starts.append(last)

        blended = np.empty(primary.shape[-1], dtype=np.float64)
        end = 0
        for start in starts:
            window = slice(start, start + length)
            other = None if auxiliary is None else auxiliary[:, window]
            inputs, _ = scale_inputs(primary[:, window], other, self.scale)
            prediction = self.model(
                torch.from_numpy(inputs).to(self._device), return_artifact=True
            )
            artifact = prediction[0].cpu().numpy().astype(np.float64)
            overlap = end - start
            if overlap > 0:
                previous = blended[start:end]
                artifact += previous.mean() - artifact[:overlap].mean()
                fade_in = np.linspace(0, 1, overlap)
                artifact[:overlap] = previous + fade_in * (
                    artifact[:overlap] - previous
                )
            blended[window] = artifact
            end = start + length
        return blended

    @torch.no_grad()
    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        if not self.supports_sampling_rate(sampling_rate_hz):
            raise ValueError(
                f"The checkpoint expects {self.sampling_rate_hz:g} Hz, "
                f"but the signals are sampled at {sampling_rate_hz:g} Hz."
            )
        if signals.ndim != 2 or not signals.shape[1]:
            raise ValueError("Expected rows with at least one sample each.")

        denoised = np.empty(signals.shape, dtype=np.float64)
        for index, row in enumerate(signals):
            start = perf_counter()
            primary, auxiliary = input_signals(
                row[np.newaxis], sampling_rate_hz, self.input_mode
            )
            length = self.window_length
            if length is not None and row.size > length:
                artifact = self._windowed_artifact(primary, auxiliary, length)
                scaled, mean = center_and_scale(primary, self.scale)
                # Match the network's float32 subtraction for whole signals.
                normalized = scaled[0] - artifact.astype(scaled.dtype)
            else:
                scaled, mean = scale_inputs(primary, auxiliary, self.scale)
                inputs = torch.from_numpy(scaled).to(self._device)
                normalized = self.model(inputs)[0].cpu().numpy()
            denoised[index] = normalized.astype(np.float64) * self.scale + mean[0]
            if signal_seconds is not None:
                signal_seconds.append(perf_counter() - start)
        return denoised


def load_denoiser(
    path: Path,
    version: str,
    model_factory: Callable[..., nn.Module],
    config: InferenceConfig,
    *,
    input_mode: SequenceInputMode = "noisy",
    windowed_inference: bool = False,
) -> Denoiser:
    """Restore the saved architecture, trained weights, and signal scaling."""
    device = select_device(config.device)
    checkpoint: SequenceCheckpoint = torch.load(
        path, map_location=device, weights_only=True
    )
    saved_mode = checkpoint.get("input_mode", "noisy")
    if saved_mode != input_mode:
        raise ValueError(
            f"Checkpoint at {path} has input mode {saved_mode!r}. "
            f"Expected {input_mode!r}."
        )
    rate = checkpoint.get("sampling_rate_hz")
    if rate is None or not isfinite(rate) or rate <= 0:
        raise ValueError(
            f"Checkpoint at {path} is missing a valid sampling rate. "
            f"Please retrain with `uv run main.py train {version}`."
        )
    scale = checkpoint["scale"]
    if not isfinite(scale) or scale <= 0:
        raise ValueError(f"Checkpoint at {path} has an invalid scale.")
    window_length = None
    if windowed_inference:
        window_length = checkpoint.get("crop_length")
        if not isinstance(window_length, int) or window_length < 1:
            raise ValueError(f"Checkpoint at {path} has an invalid crop length.")
    model = model_factory(**checkpoint["model_settings"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    subjects = checkpoint.get("train_subjects")
    train_subjects = None if subjects is None else tuple(subjects)
    loaded = LoadedSequenceDenoiser(
        model, scale, rate, device, train_subjects,
        input_mode=input_mode, window_length=window_length,
    )
    if (datasets := checkpoint.get("train_subjects_by_dataset")) is not None:
        loaded.train_subjects_by_dataset = {
            name: tuple(subjects) for name, subjects in datasets.items()
        }
    return loaded
