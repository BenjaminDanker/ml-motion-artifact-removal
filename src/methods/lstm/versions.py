"""Registered LSTM versions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from config import InferenceConfig, LSTMTrainingConfig
from methods.base import Denoiser, TrainingResult, Version

if TYPE_CHECKING:
    from simulation.training_pairs import TrainingPairs
    from training.splits import SignalSplit


@dataclass(frozen=True)
class LSTMVersion(Version):
    training: LSTMTrainingConfig = field(default_factory=LSTMTrainingConfig)

    def load(self, config: InferenceConfig) -> Denoiser:
        self.require_checkpoint()
        from methods.lstm.model import load_denoiser

        return load_denoiser(self.checkpoint_file, self.name, config)

    def train(self, pairs: TrainingPairs, split: SignalSplit) -> TrainingResult:
        from methods.lstm.train import train

        return train(pairs, split, self.training, self.checkpoint_file)


VERSIONS = (LSTMVersion(name="lstm_v1_last-sample", family="lstm"),)
