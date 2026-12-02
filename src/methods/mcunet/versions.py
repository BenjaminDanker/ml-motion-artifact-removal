"""Registered multichannel U-Net versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from config import SequenceTrainingConfig
from datasets import ds006377, ds007420
from methods.sequence import ModelSettings, SequenceVersion

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class ChannelAttentionUNetVersion(SequenceVersion):
    widths: tuple[int, ...] = (32, 64, 128, 256)

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        from methods.mcunet.model import ChannelAttentionUNet

        return ChannelAttentionUNet, {"widths": self.widths}


VERSIONS = (
    ChannelAttentionUNetVersion(
        name="mcunet_v1_channel-attention",
        family="mcunet",
        training=SequenceTrainingConfig(num_steps=24000, batch_size=4),
        background_datasets=(ds007420.NAME, ds006377.NAME),
        input_mode="hbo-hbr",
        channels_per_crop=16,
        windowed_inference=True,
    ),
)
