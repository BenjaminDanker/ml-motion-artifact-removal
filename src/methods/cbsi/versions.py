"""Correlation-based signal improvement (Cui et al. 2010)."""

from dataclasses import dataclass

import numpy as np

from config import CLASSICAL_DENOISING, DenoisingConfig, InferenceConfig
from methods.base import ChromophoreDenoiser, Denoiser, Version


class CBSIDenoiser(ChromophoreDenoiser):
    """Use the negative correlation between clean HbO and HbR."""

    def denoise_run(
        self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
        sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        wavelengths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if hbo.ndim != 2 or hbo.shape != hbr.shape or not hbo.shape[1]:
            raise ValueError("Expected matching HbO and HbR rows with samples.")

        hbo_std, hbr_std = (values.std(axis=-1) for values in (hbo, hbr))
        # CBSI is undefined when either chromophore has zero variance.
        valid = (np.ptp(hbo, axis=-1) > 0) & (np.ptp(hbr, axis=-1) > 0)
        alpha = (hbo_std[valid] / hbr_std[valid])[:, None]
        corrected_hbo = hbo.astype(float, copy=True)
        corrected_hbr = hbr.astype(float, copy=True)
        corrected_hbo[valid] = (hbo[valid] - alpha * hbr[valid]) / 2
        corrected_hbr[valid] = -corrected_hbo[valid] / alpha
        return corrected_hbo, corrected_hbr


@dataclass(frozen=True)
class CBSIVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING

    @property
    def requires_hbr(self) -> bool:
        return True

    def load(self, config: InferenceConfig) -> Denoiser:
        return CBSIDenoiser()


VERSIONS = (CBSIVersion(name="cbsi_v1_correlation", family="cbsi"),)
