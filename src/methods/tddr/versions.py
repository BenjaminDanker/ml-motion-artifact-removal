"""Registered TDDR versions."""

from dataclasses import dataclass

from config import CLASSICAL_DENOISING, DenoisingConfig, InferenceConfig
from methods.base import Denoiser, Version


@dataclass(frozen=True)
class TDDRVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING

    def load(self, config: InferenceConfig) -> Denoiser:
        from methods.cedalion import CedalionDenoiser

        from cedalion.sigproc.motion_correct import tddr

        # TDDR uses an order-3 Butterworth low-pass internally.
        return CedalionDenoiser(tddr, low_pass_hz=0.5, filter_padlen=12)


VERSIONS = (TDDRVersion(name="tddr_v1_cedalion", family="tddr"),)
