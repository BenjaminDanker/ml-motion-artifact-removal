"""Version entry points shared by learned whole-sequence models."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from config import (
    CLASSICAL_DENOISING,
    ArtifactBankConfig,
    DenoisingConfig,
    InferenceConfig,
    SequenceTrainingConfig,
)
from datasets import ds007420
from methods.base import Denoiser, TrainingResult, Version

if TYPE_CHECKING:
    from torch import nn

    from methods.sequence_inputs import SequenceInputMode
    from simulation.artifact_bank import ArtifactBank
    from simulation.run import RunSimulationConfig
    from simulation.training_pairs import TrainingPairs
    from training.background import Background
    from training.splits import PreparedSplit


ModelSettings = dict[str, int | str | tuple[int, ...]]


@dataclass(frozen=True)
class SequenceVersion(Version):
    training: SequenceTrainingConfig | None = field(
        default_factory=SequenceTrainingConfig
    )
    denoising: DenoisingConfig = CLASSICAL_DENOISING
    background_datasets: tuple[str, ...] = (ds007420.NAME,)
    background_weights: tuple[float, ...] | None = None
    background_sampling_rate_hz: float = ds007420.SAMPLING_RATE_HZ
    legacy_background: bool = False
    artifact_bank: ArtifactBankConfig | None = None
    input_mode: SequenceInputMode = "noisy"
    windowed_inference: bool = False
    channels_per_crop: int | None = None
    output_low_pass_hz: float | None = None
    motion_gate: float | None = None
    run_simulation: RunSimulationConfig | None = None
    imu_clean_background: bool = field(default=False, kw_only=True)
    imu_require_sensor: bool = field(default=False, kw_only=True)

    @property
    def uses_ragged_background(self) -> bool:
        """Use independent run grids for multi-dataset or IMU-cleaned preparation."""
        return not self.legacy_background or self.imu_clean_background

    @property
    def requires_hbr(self) -> bool:
        return self.input_mode == "hbo-hbr"

    @property
    def input_channels(self) -> int:
        return 2 if self.input_mode in ("tddr-input", "hbo-hbr") else 1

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
            self.checkpoint_file,
            self.checkpoint_version,
            model_factory,
            config,
            input_mode=self.input_mode,
            windowed_inference=self.windowed_inference,
            channel_group=self.channels_per_crop,
            output_low_pass_hz=self.output_low_pass_hz,
            motion_gate=self.motion_gate,
        )

    def load_artifact_banks(
        self, split: PreparedSplit, *, prepare: bool = False,
    ) -> dict[str, tuple[ArtifactBank, Path]]:
        """Resolve the separate banks for the prepared ds007420 subject subsets."""
        if self.artifact_bank is None:
            return {}

        from training.artifact_cache import load_artifact_bank

        if not isinstance(split, dict) or ds007420.NAME not in split:
            raise ValueError("Artifact bank training requires a ds007420 split.")
        original = split[ds007420.NAME]
        if set(original.train_subjects).intersection(original.validation_subjects):
            raise ValueError(
                "Training and validation artifact bank subjects must be disjoint."
            )
        preprocessing = replace(
            self.denoising.preprocessing,
            target_sampling_rate_hz=self.background_sampling_rate_hz,
        )
        config = self.preparation
        return {
            subset: load_artifact_bank(
                config.paths, getattr(original, f"{subset}_subjects"), preprocessing,
                self.artifact_bank.power_factor,
                prepare=prepare, rebuild=config.rerun_preprocessing,
            )
            for subset in ("train", "validation")
        }

    def train(
        self, data: TrainingPairs | Background, split: PreparedSplit, *,
        workers: int = 0,
    ) -> TrainingResult:
        """Fit the sequence model on randomized crops of the background."""
        if not self.trainable or self.training is None:
            return super().train(data, split)

        from training.background import BackgroundSignals, RaggedBackground
        from training.sequence import train

        if not isinstance(data, (BackgroundSignals, RaggedBackground)):
            raise TypeError(f"{self.name} needs prepared background signals.")
        model_factory, model_settings = self.model_spec()
        banks = self.load_artifact_banks(split)
        fraction = self.artifact_bank.fraction if self.artifact_bank else 0.5
        return train(
            data,
            split,
            self.training,
            model_factory,
            model_settings,
            self.checkpoint_file,
            input_mode=self.input_mode,
            channels_per_crop=self.channels_per_crop,
            dataset_weights=self.background_weights,
            artifact_banks={name: bank for name, (bank, _) in banks.items()},
            artifact_bank_fraction=fraction,
            run_simulation=self.run_simulation,
            workers=workers,
        )
