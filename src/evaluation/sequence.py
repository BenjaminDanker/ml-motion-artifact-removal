"""Restore sequence checkpoints and denoise whole rows of HbO."""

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
from training.device import select_device
from training.normalization import center_and_scale

if TYPE_CHECKING:
    from training.sequence import SequenceCheckpoint


class LoadedSequenceDenoiser(Denoiser):
    """Center, scale, and denoise each signal without splitting it in time."""

    def __init__(
        self,
        model: nn.Module,
        scale: float,
        sampling_rate_hz: float,
        device: torch.device,
        train_subjects: tuple[int, ...] | None,
    ) -> None:
        self.model = model.eval()
        self.scale = scale
        self.sampling_rate_hz = sampling_rate_hz
        self.device = str(device)
        self._device = device
        self.train_subjects = train_subjects

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        return isclose(sampling_rate_hz, self.sampling_rate_hz)

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        return 1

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
            scaled, mean = center_and_scale(row[np.newaxis], self.scale)
            prediction = self.model(torch.from_numpy(scaled).to(self._device))
            normalized = prediction[0].cpu().numpy().astype(np.float64)
            denoised[index] = normalized * self.scale + mean[0]
            if signal_seconds is not None:
                signal_seconds.append(perf_counter() - start)
        return denoised


def load_denoiser(
    path: Path,
    version: str,
    model_factory: Callable[..., nn.Module],
    config: InferenceConfig,
) -> Denoiser:
    """Restore the saved architecture, trained weights, and signal scaling."""
    device = select_device(config.device)
    checkpoint: SequenceCheckpoint = torch.load(
        path, map_location=device, weights_only=True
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
    model = model_factory(**checkpoint["model_settings"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    subjects = checkpoint.get("train_subjects")
    train_subjects = None if subjects is None else tuple(subjects)
    loaded = LoadedSequenceDenoiser(model, scale, rate, device, train_subjects)
    if (datasets := checkpoint.get("train_subjects_by_dataset")) is not None:
        loaded.train_subjects_by_dataset = {
            name: tuple(subjects) for name, subjects in datasets.items()
        }
    return loaded
