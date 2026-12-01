"""Adapt individual HbO rows to Cedalion's time-series conventions."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import xarray as xr

from methods.base import Denoiser
from third_party_setup import configure_pysnirf2_logging

configure_pysnirf2_logging()


class CedalionDenoiser(Denoiser):
    """Run a Cedalion correction independently on each row."""

    def __init__(
        self,
        correct: Callable[[xr.DataArray], xr.DataArray],
        *,
        low_pass_hz: float,
        filter_padlen: int,
        frame_size_sec: float = 0,
    ) -> None:
        self.correct = correct
        self.low_pass_hz = low_pass_hz
        self.filter_padlen = filter_padlen
        self.frame_size_sec = frame_size_sec

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        return bool(np.isfinite(sampling_rate_hz)) and (
            sampling_rate_hz > 2 * self.low_pass_hz
        )

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        frame = round(self.frame_size_sec * sampling_rate_hz)
        odd_frame = frame + (frame % 2 == 0)
        return max(self.filter_padlen + 1, odd_frame)

    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        minimum_rate = 2 * self.low_pass_hz
        if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= minimum_rate:
            raise ValueError(
                "Cedalion correction requires a sampling rate above "
                f"{minimum_rate:g} Hz."
            )
        minimum_samples = self.minimum_samples(sampling_rate_hz)
        if signals.ndim != 2 or signals.shape[1] < minimum_samples:
            raise ValueError(
                f"Cedalion correction requires at least {minimum_samples} samples per row."
            )

        samples = np.arange(signals.shape[1])
        coords = {
            "channel": [0],
            "wavelength": ["HbO"],
            "time": ("time", samples / sampling_rate_hz, {"units": "s"}),
            "samples": ("time", samples),
        }
        denoised = np.empty(signals.shape, dtype=float)
        for index, row in enumerate(signals):
            start = perf_counter()
            # Cedalion uses wavelength as the second dimension even for HbO.
            series = xr.DataArray(
                row[None, None, :].astype(float),
                dims=("channel", "wavelength", "time"),
                coords=coords,
            ).pint.quantify("M * mm")
            corrected = self.correct(series)
            # SplineSG drops the unit metadata, but keeps values in input units.
            denoised[index] = (
                corrected.pint.dequantify().isel(channel=0, wavelength=0).to_numpy()
            )
            if signal_seconds is not None:
                signal_seconds.append(perf_counter() - start)
        return denoised
