"""Registered wavelet versions."""

from dataclasses import dataclass

import xarray as xr

from config import CLASSICAL_DENOISING, DenoisingConfig, InferenceConfig
from methods.base import Denoiser, Version


@dataclass(frozen=True)
class WaveletVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING
    iqr: float = 1.5

    def load(self, config: InferenceConfig) -> Denoiser:
        from methods.cedalion import CedalionDenoiser

        from cedalion.sigproc.motion_correct import motion_correct_wavelet

        def correct(series: xr.DataArray) -> xr.DataArray:
            # Cedalion's wavelet correction expects unitless optical density.
            return motion_correct_wavelet(series.pint.dequantify(), iqr=self.iqr)

        # Wavelet correction has no internal filter; the 0.5 Hz preprocessing
        # low-pass sets the lowest usable sampling rate. Its stationary wavelet
        # transform needs at least four samples.
        return CedalionDenoiser(
            correct,
            low_pass_hz=0.5,
            filter_padlen=3,
        )


VERSIONS = (WaveletVersion(name="wavelet_v1_cedalion", family="wavelet"),)
