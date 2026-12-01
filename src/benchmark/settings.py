"""Frozen settings and subject protection for the shared benchmark."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from config import CLASSICAL_DENOISING, PathsConfig, PreprocessingConfig
from simulation.randomized import RandomizedSimulationConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str = "benchmark_v1"
    paths: PathsConfig = field(default_factory=PathsConfig)
    subjects: tuple[int, ...] = (171, 182)
    sampling_rate_hz: float = 1 / 0.114688  # Native ds007420 sample interval.
    skip_leading_samples: int = 19
    artifact_dilation_samples: int = 19
    random_seed: int = 123
    background_preprocessing: PreprocessingConfig = field(
        default_factory=PreprocessingConfig
    )
    simulation: RandomizedSimulationConfig = field(
        default_factory=RandomizedSimulationConfig
    )
    motion_pattern: str = "*task-Motion_nirs.snirf"
    motion_window_sec: tuple[float, float] = (-1, 6)
    quiet_margin_sec: float = 3
    motion_reference_preprocessing: PreprocessingConfig = (
        CLASSICAL_DENOISING.preprocessing
    )

    def __post_init__(self) -> None:
        if not self.subjects:
            raise ValueError("The benchmark requires at least one subject.")
        if not isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0:
            raise ValueError(f"{self.name} requires a finite, positive sampling rate.")
        if min(self.skip_leading_samples, self.artifact_dilation_samples) < 0:
            raise ValueError("Sample skipping and event dilation must be nonnegative.")

    def require_subjects(self, subjects: Iterable[int], description: str) -> None:
        """Require data for every benchmark subject."""
        if missing := sorted(set(self.subjects).difference(subjects)):
            raise ValueError(
                f"{self.name} is missing {description} for subjects {missing}."
            )

    def check_split(self, raw_data_dir: Path, subjects: Iterable[int]) -> None:
        """Prevent benchmark subjects from appearing in training or validation."""
        dataset = self.paths.raw_data_dir
        same_openneuro_id = (
            dataset.name.startswith("ds")
            and dataset.name[2:].isdecimal()
            and raw_data_dir.name == dataset.name
        )
        if raw_data_dir.resolve() != dataset.resolve() and not same_openneuro_id:
            return
        if overlap := sorted(set(self.subjects).intersection(subjects)):
            raise ValueError(
                f"{self.name} test subjects {overlap} are in the training or "
                f"validation split for {raw_data_dir}. Keep them in the test split."
            )


BENCHMARK_V1 = BenchmarkConfig()
