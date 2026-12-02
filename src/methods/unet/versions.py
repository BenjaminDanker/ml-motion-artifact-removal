"""Registered U-Net versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from config import ArtifactBankConfig, SequenceTrainingConfig
from datasets import ds006377, ds007420
from methods.sequence import ModelSettings, SequenceVersion

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class UNetVersion(SequenceVersion):
    widths: tuple[int, ...] = (32, 64, 128, 256)

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        from methods.unet.model import ResidualUNet

        return ResidualUNet, {"widths": self.widths}


VERSIONS = (
    UNetVersion(name="unet_v1_residual-60s", family="unet", legacy_background=True),
    UNetVersion(
        name="unet_v2_two-datasets",
        family="unet",
        training=SequenceTrainingConfig(num_steps=24000),
        background_datasets=(ds007420.NAME, ds006377.NAME),
    ),
    UNetVersion(
        name="unet_v3_real-artifacts",
        family="unet",
        training=SequenceTrainingConfig(num_steps=24000),
        background_datasets=(ds007420.NAME, ds006377.NAME),
        artifact_bank=ArtifactBankConfig(),
    ),
)
