"""Registered targeted PCA baseline."""

from dataclasses import dataclass

from config import CLASSICAL_DENOISING, DenoisingConfig, InferenceConfig
from methods.base import Denoiser, Version


@dataclass(frozen=True)
class TargetedPCAVersion(Version):
    denoising: DenoisingConfig = CLASSICAL_DENOISING

    @property
    def requires_hbr(self) -> bool:
        return True

    def load(self, config: InferenceConfig) -> Denoiser:
        from methods.pca.targeted import TargetedPCADenoiser

        return TargetedPCADenoiser()


VERSIONS = (TargetedPCAVersion(name="pca_v1_tpca", family="pca"),)
