"""Registered U-Net versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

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


VERSIONS = (UNetVersion(name="unet_v1_residual-60s", family="unet"),)
