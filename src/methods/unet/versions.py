"""Registered U-Net versions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

from config import ArtifactBankConfig, SequenceTrainingConfig
from datasets import ds006377, ds007420
from methods.sequence import ModelSettings, SequenceVersion
from simulation.run import BROAD_MOTION, RunSimulationConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class UNetVersion(SequenceVersion):
    widths: tuple[int, ...] = (32, 64, 128, 256)
    temporal_attention: bool = False

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        from methods.unet.model import ResidualUNet

        settings: ModelSettings = {"widths": self.widths}
        if self.input_channels != 1:
            settings["input_channels"] = self.input_channels
        if self.requires_hbr:
            settings["output_channels"] = 2
        if self.temporal_attention:
            from methods.unet.attention import TemporalAttentionUNet

            return TemporalAttentionUNet, settings
        return ResidualUNet, settings


TWO_DATASETS = UNetVersion(
    name="unet_v2_two-datasets",
    family="unet",
    training=SequenceTrainingConfig(num_steps=24000),
    background_datasets=(ds007420.NAME, ds006377.NAME),
)

LONG_COSINE_TRAINING = SequenceTrainingConfig(
    num_steps=72000, cosine_warmup_steps=1000,
)

LONG_COSINE = replace(
    TWO_DATASETS, name="unet_v9_long-cosine", windowed_inference=True,
    training=LONG_COSINE_TRAINING,
)

HBO_HBR_LONG = replace(
    LONG_COSINE, name="unet_v10_hbo-hbr-long", input_mode="hbo-hbr",
)

# unet_v10's training simulation with only BROAD_MOTION's optical breadth added.
BROAD_TRAINING = RunSimulationConfig(
    hbr_hrf=True, chromophore_artifacts=True,
    artifact_lowpass_probability=SequenceTrainingConfig.artifact_lowpass_probability,
    artifact_wavelength_pairs=BROAD_MOTION.artifact_wavelength_pairs,
    artifact_wavelength_ratio_range=BROAD_MOTION.artifact_wavelength_ratio_range,
)

HBO_HBR_BROAD = replace(
    HBO_HBR_LONG, name="unet_v14_hbo-hbr-broad", run_simulation=BROAD_TRAINING,
)

HBO_HBR_BROAD_GATED = replace(
    HBO_HBR_BROAD, name="unet_v15_hbo-hbr-broad-gated", training=None,
    checkpoint_source=HBO_HBR_BROAD.name, output_low_pass_hz=0.5, motion_gate=1.0,
)

# Half to five times the default, up to one spike per 6 s and shift per 12 s.
DENSE_TRAINING = replace(BROAD_TRAINING, artifact_rate_scale_range=(0.5, 5.0))

HBO_HBR_DENSE = replace(
    HBO_HBR_BROAD, name="unet_v16_hbo-hbr-dense", run_simulation=DENSE_TRAINING,
)

HBO_HBR_DENSE_TRANSFORMER = replace(
    HBO_HBR_DENSE, name="unet_v18_hbo-hbr-dense-transformer", temporal_attention=True,
)

SequenceVersionT = TypeVar("SequenceVersionT", bound=SequenceVersion)


def dense_gated(version: SequenceVersionT, name: str) -> SequenceVersionT:
    """Reuse a dense model checkpoint with the v17 post-processing settings."""
    return replace(
        version, name=name, training=None, checkpoint_source=version.name,
        output_low_pass_hz=HBO_HBR_BROAD_GATED.output_low_pass_hz,
        motion_gate=HBO_HBR_BROAD_GATED.motion_gate,
    )


VERSIONS = (
    UNetVersion(name="unet_v1_residual-60s", family="unet", legacy_background=True),
    TWO_DATASETS,
    UNetVersion(
        name="unet_v3_real-artifacts",
        family="unet",
        training=SequenceTrainingConfig(num_steps=24000),
        background_datasets=(ds007420.NAME, ds006377.NAME),
        artifact_bank=ArtifactBankConfig(),
    ),
    replace(
        TWO_DATASETS,
        name="unet_v4_windowed",
        training=None,
        checkpoint_source=TWO_DATASETS.name,
        windowed_inference=True,
    ),
    replace(
        TWO_DATASETS, name="unet_v5_tddr-first",
        input_mode="tddr-first", windowed_inference=True,
    ),
    replace(
        TWO_DATASETS, name="unet_v6_tddr-input",
        input_mode="tddr-input", windowed_inference=True,
    ),
    replace(
        TWO_DATASETS, name="unet_v7_hbo-hbr",
        input_mode="hbo-hbr", windowed_inference=True,
    ),
    replace(
        TWO_DATASETS, name="unet_v8_transformer-bottleneck",
        temporal_attention=True, windowed_inference=True,
    ),
    LONG_COSINE,
    HBO_HBR_LONG,
    replace(
        TWO_DATASETS, name="unet_v11_tddr-first-long", input_mode="tddr-first",
        windowed_inference=True,
        training=SequenceTrainingConfig(num_steps=72000, cosine_warmup_steps=1000),
    ),
    replace(
        LONG_COSINE, name="unet_v12_gated", training=None,
        checkpoint_source=LONG_COSINE.name, output_low_pass_hz=0.5, motion_gate=1.0,
    ),
    replace(
        HBO_HBR_LONG, name="unet_v13_hbo-hbr-gated", training=None,
        checkpoint_source=HBO_HBR_LONG.name, output_low_pass_hz=0.5, motion_gate=1.0,
    ),
    HBO_HBR_BROAD,
    HBO_HBR_BROAD_GATED,
    HBO_HBR_DENSE,
    dense_gated(HBO_HBR_DENSE, "unet_v17_hbo-hbr-dense-gated"),
    HBO_HBR_DENSE_TRANSFORMER,
    dense_gated(
        HBO_HBR_DENSE_TRANSFORMER, "unet_v19_hbo-hbr-dense-transformer-gated",
    ),
)
