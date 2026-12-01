"""Registered SplineSG versions."""

from dataclasses import dataclass
from functools import partial

from config import (
    CLASSICAL_DENOISING,
    DenoisingConfig,
    InferenceConfig,
    PreprocessingConfig,
)
from methods.base import Denoiser, Version


@dataclass(frozen=True)
class SplineSGVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING
    spline_p: float = PreprocessingConfig.spline_p
    spline_frame_size_sec: float = PreprocessingConfig.spline_frame_size_sec

    def load(self, config: InferenceConfig) -> Denoiser:
        from methods.cedalion import CedalionDenoiser

        from cedalion import units
        from cedalion.sigproc.motion_correct import motion_correct_splineSG

        correct = partial(
            motion_correct_splineSG,
            p=self.spline_p,
            frame_size=self.spline_frame_size_sec * units.s,
        )
        # SplineSG uses an order-4 Butterworth low-pass internally.
        return CedalionDenoiser(
            correct,
            low_pass_hz=2,
            filter_padlen=15,
            frame_size_sec=self.spline_frame_size_sec,
        )


VERSIONS = (SplineSGVersion(name="splinesg_v1_cedalion", family="splinesg"),)
