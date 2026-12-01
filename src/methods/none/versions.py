"""Registered versions that leave the input unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from config import CLASSICAL_DENOISING, DenoisingConfig, InferenceConfig
from methods.base import Denoiser, Version

if TYPE_CHECKING:
    import numpy as np


class IdentityDenoiser(Denoiser):
    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        if signal_seconds is not None:
            signal_seconds.extend([0.0] * len(signals))
        return signals


@dataclass(frozen=True)
class UncorrectedVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING

    def load(self, config: InferenceConfig) -> Denoiser:
        return IdentityDenoiser()


VERSIONS = (UncorrectedVersion(name="none_v1_uncorrected", family="none"),)
