"""Registered LSTM versions."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from config import (
    ArtifactBankConfig,
    InferenceConfig,
    LSTMTrainingConfig,
    SequenceTrainingConfig,
)
from datasets import ds006377, ds007420
from methods.base import Denoiser, TrainingResult, Version
from methods.sequence import ModelSettings, SequenceVersion

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

    from simulation.training_pairs import TrainingPairs
    from training.background import Background
    from training.splits import PreparedSplit


@dataclass(frozen=True)
class LSTMVersion(Version):
    training: LSTMTrainingConfig = field(default_factory=LSTMTrainingConfig)

    def load(self, config: InferenceConfig) -> Denoiser:
        self.require_checkpoint()
        from methods.lstm.model import load_denoiser

        return load_denoiser(self.checkpoint_file, self.checkpoint_version, config)

    def train(
        self, pairs: TrainingPairs | Background, split: PreparedSplit
    ) -> TrainingResult:
        if not self.trainable:
            return super().train(pairs, split)

        from methods.lstm.train import train
        from simulation.training_pairs import TrainingPairs
        from training.splits import SignalSplit

        if not isinstance(pairs, TrainingPairs) or not isinstance(split, SignalSplit):
            raise TypeError(f"{self.name} needs prepared training pairs.")
        return train(pairs, split, self.training, self.checkpoint_file)


@dataclass(frozen=True)
class BidirectionalLSTMVersion(SequenceVersion):
    hidden_size: int = 64
    num_layers: int = 2

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        from methods.lstm.bidirectional import BidirectionalLSTM

        settings: ModelSettings = {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
        }
        if self.input_channels != 1:
            settings["input_channels"] = self.input_channels
        if self.requires_hbr:
            settings["output_channels"] = 2
        return BidirectionalLSTM, settings


TWO_DATASETS = BidirectionalLSTMVersion(
    name="lstm_v3_two-datasets",
    family="lstm",
    training=SequenceTrainingConfig(num_steps=24000),
    background_datasets=(ds007420.NAME, ds006377.NAME),
)

LONG_COSINE = replace(
    TWO_DATASETS, name="lstm_v8_long-cosine",
    training=SequenceTrainingConfig(num_steps=72000, cosine_warmup_steps=1000),
)


VERSIONS = (
    LSTMVersion(name="lstm_v1_last-sample", family="lstm"),
    BidirectionalLSTMVersion(
        name="lstm_v2_bidirectional-60s", family="lstm", legacy_background=True
    ),
    TWO_DATASETS,
    BidirectionalLSTMVersion(
        name="lstm_v4_real-artifacts",
        family="lstm",
        training=SequenceTrainingConfig(num_steps=24000),
        background_datasets=(ds007420.NAME, ds006377.NAME),
        artifact_bank=ArtifactBankConfig(),
    ),
    replace(TWO_DATASETS, name="lstm_v5_tddr-first", input_mode="tddr-first"),
    replace(TWO_DATASETS, name="lstm_v6_tddr-input", input_mode="tddr-input"),
    replace(TWO_DATASETS, name="lstm_v7_hbo-hbr", input_mode="hbo-hbr"),
    LONG_COSINE,
    replace(
        TWO_DATASETS, name="lstm_v9_hbo-hbr-long", input_mode="hbo-hbr",
        training=SequenceTrainingConfig(num_steps=72000, cosine_warmup_steps=1000),
    ),
    replace(
        LONG_COSINE, name="lstm_v10_gated", training=None,
        checkpoint_source=LONG_COSINE.name, output_low_pass_hz=0.5, motion_gate=1.0,
    ),
)
