"""Version entry points shared by learned whole-sequence models."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from config import (
    CLASSICAL_DENOISING,
    DenoisingConfig,
    InferenceConfig,
    SequenceTrainingConfig,
)
from datasets import ds007420
from methods.base import Denoiser, TrainingResult, Version

if TYPE_CHECKING:
    from torch import nn

    from simulation.training_pairs import TrainingPairs
    from training.background import Background
    from training.splits import PreparedSplit


ModelSettings = dict[str, int | tuple[int, ...]]


@dataclass(frozen=True)
class SequenceVersion(Version):
    training: SequenceTrainingConfig = field(
        default_factory=SequenceTrainingConfig
    )
    denoising: DenoisingConfig = CLASSICAL_DENOISING
    background_datasets: tuple[str, ...] = (ds007420.NAME,)
    background_weights: tuple[float, ...] | None = None
    background_sampling_rate_hz: float = ds007420.SAMPLING_RATE_HZ
    legacy_background: bool = False

    @property
    def training_data_file(self) -> Path:
        return self.processed_dir / "background.npz"

    @abstractmethod
    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        """Return the family model constructor and this version's settings."""

    def load(self, config: InferenceConfig) -> Denoiser:
        self.require_checkpoint()
        from evaluation.sequence import load_denoiser

        model_factory, _ = self.model_spec()
        return load_denoiser(
            self.checkpoint_file, self.name, model_factory, config
        )

    def train(
        self, data: TrainingPairs | Background, split: PreparedSplit
    ) -> TrainingResult:
        """Fit the sequence model on randomized crops of the background."""
        from training.background import BackgroundSignals, RaggedBackground
        from training.sequence import train

        if not isinstance(data, (BackgroundSignals, RaggedBackground)):
            raise TypeError(f"{self.name} needs prepared background signals.")
        model_factory, model_settings = self.model_spec()
        return train(
            data,
            split,
            self.training,
            model_factory,
            model_settings,
            self.checkpoint_file,
            dataset_weights=self.background_weights,
        )
