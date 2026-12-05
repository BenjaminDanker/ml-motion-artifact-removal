"""Interfaces for method versions and loaded denoisers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from config import (
    DenoisingConfig,
    InferenceConfig,
    PreparationConfig,
    SequenceTrainingConfig,
    TrainingConfig,
)

if TYPE_CHECKING:
    import numpy as np

    from simulation.training_pairs import TrainingPairs
    from training.background import Background
    from training.splits import PreparedSplit


class Denoiser(ABC):
    """A loaded method that corrects rows of HbO in M·mm."""

    device: str = "cpu"
    sampling_rate_hz: float | None = None
    # Leading samples returned unchanged, and the subjects a learned method saw.
    passthrough_samples: int = 0
    train_subjects: tuple[int, ...] | None = None
    train_subjects_by_dataset: dict[str, tuple[int, ...]] | None = None
    requires_wavelengths: bool = False

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        """Return whether the method can correct signals at this rate."""
        return True

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        """Return the shortest recording this method can denoise."""
        return 2

    @abstractmethod
    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        """Return corrected signals of the same shape and optionally time each row."""

    def denoise_run(
        self,
        hbo: np.ndarray,
        hbr: np.ndarray,
        channel_labels: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
        wavelengths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Correct a run in (channels, samples) order and optionally return HbR.

        Wavelengths in nm are supplied to methods that need optical density.
        """
        return self.denoise(hbo, sampling_rate_hz, signal_seconds=signal_seconds), None


class ChromophoreDenoiser(Denoiser):
    """Base for methods that require both HbO and HbR."""

    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        raise ValueError(
            "This method requires HbO and HbR. Use benchmark_v3 or denoise_run."
        )


class TrainingResult(TypedDict):
    """Training losses, timings and device for the training report."""

    device: str
    losses: dict[str, list[float]]
    timings: dict[str, float | list[float]]
    workers: NotRequired[int]
    steps: NotRequired[list[int]]
    best_step: NotRequired[int]
    skipped_runs: NotRequired[dict[str, dict[str, int]]]


@dataclass(frozen=True)
class Version(ABC):
    """Settings and entry points for one named method version."""

    name: str
    family: str
    preparation: PreparationConfig = field(default_factory=PreparationConfig)
    training: TrainingConfig | SequenceTrainingConfig | None = None
    evaluation: InferenceConfig = field(default_factory=InferenceConfig)
    denoising: DenoisingConfig = field(default_factory=DenoisingConfig)
    checkpoint_source: str | None = None

    @property
    def requires_hbr(self) -> bool:
        """Return whether evaluation needs a benchmark with both chromophores."""
        return False

    @property
    def trainable(self) -> bool:
        return self.training is not None and self.checkpoint_source is None

    @property
    def uses_checkpoint(self) -> bool:
        return self.trainable or self.checkpoint_source is not None

    @property
    def checkpoint_version(self) -> str:
        return self.checkpoint_source or self.name

    @property
    def processed_dir(self) -> Path:
        return self.preparation.paths.processed_root / self.name

    @property
    def results_dir(self) -> Path:
        return self.preparation.paths.results_root / self.name

    @property
    def checkpoint_file(self) -> Path:
        root = self.preparation.paths.results_root
        return root / self.checkpoint_version / "model.pt"

    @property
    def training_pairs_file(self) -> Path:
        return self.processed_dir / "training_pairs.npz"

    @property
    def training_data_file(self) -> Path:
        return self.training_pairs_file

    @property
    def data_split_file(self) -> Path:
        return self.processed_dir / "data_split.npz"

    @property
    def denoised_benchmark_file(self) -> Path:
        return self.processed_dir / "denoised_benchmark.npz"

    @property
    def denoised_motion_file(self) -> Path:
        return self.processed_dir / "denoised_benchmark_motion.npz"

    def require_checkpoint(self) -> None:
        """Name the training command if the checkpoint is missing."""
        if not self.checkpoint_file.is_file():
            command = f"uv run main.py train {self.checkpoint_version}"
            raise FileNotFoundError(
                f"Checkpoint file is missing at {self.checkpoint_file}. "
                f"Run `uv run main.py model download {self.checkpoint_version}` "
                f"to install released weights, or `{command}` to train locally."
            )

    @abstractmethod
    def load(self, config: InferenceConfig) -> Denoiser:
        """Load the version for evaluation or denoising."""

    def train(
        self, data: TrainingPairs | Background, split: PreparedSplit
    ) -> TrainingResult:
        """Fit a learned version, save its checkpoint, and return report fields."""
        raise NotImplementedError(f"{self.name} has no training step.")
