"""Registered multichannel U-Net versions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from config import SequenceTrainingConfig
from datasets import ds006377, ds007420, rest_movie_working_memory
from methods.sequence import ModelSettings, SequenceVersion
from methods.unet.versions import DENSE_TRAINING, LONG_COSINE_TRAINING, dense_gated

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class ChannelAttentionUNetVersion(SequenceVersion):
    widths: tuple[int, ...] = (32, 64, 128, 256)

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        from methods.mcunet.model import ChannelAttentionUNet

        return ChannelAttentionUNet, {"widths": self.widths}


CHANNEL_ATTENTION = ChannelAttentionUNetVersion(
    name="mcunet_v1_channel-attention",
    family="mcunet",
    training=SequenceTrainingConfig(num_steps=24000, batch_size=4),
    background_datasets=(ds007420.NAME, ds006377.NAME),
    input_mode="hbo-hbr",
    channels_per_crop=16,
    windowed_inference=True,
)

DENSE_CHANNEL_TRAINING = replace(LONG_COSINE_TRAINING, batch_size=4)

CHANNEL_ATTENTION_DENSE = replace(
    CHANNEL_ATTENTION, name="mcunet_v2_channel-attention-dense",
    training=DENSE_CHANNEL_TRAINING,
    run_simulation=replace(DENSE_TRAINING, shared_motion=True),
)

CHANNEL_ATTENTION_IMU_CLEAN = replace(
    CHANNEL_ATTENTION_DENSE, name="mcunet_v4_channel-attention-imu-clean",
    background_datasets=(
        *CHANNEL_ATTENTION_DENSE.background_datasets, rest_movie_working_memory.NAME,
    ),
    imu_clean_background=True,
)

CHANNEL_ATTENTION_SENSOR_CHECKED = replace(
    CHANNEL_ATTENTION_IMU_CLEAN,
    name="mcunet_v6_channel-attention-sensor-checked",
    training=replace(DENSE_CHANNEL_TRAINING, step_seeded_batches=True),
    imu_require_sensor=True,
)

VERSIONS = (
    CHANNEL_ATTENTION,
    CHANNEL_ATTENTION_DENSE,
    dense_gated(CHANNEL_ATTENTION_DENSE, "mcunet_v3_channel-attention-dense-gated"),
    CHANNEL_ATTENTION_IMU_CLEAN,
    dense_gated(
        CHANNEL_ATTENTION_IMU_CLEAN, "mcunet_v5_channel-attention-imu-clean-gated"
    ),
    CHANNEL_ATTENTION_SENSOR_CHECKED,
    dense_gated(
        CHANNEL_ATTENTION_SENSOR_CHECKED,
        "mcunet_v7_channel-attention-sensor-checked-gated",
    ),
)
