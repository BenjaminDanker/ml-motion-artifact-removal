"""Frozen settings and subject protection for the shared benchmark."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from pathlib import Path

from config import CLASSICAL_DENOISING, PathsConfig, PreprocessingConfig
from datasets import ds005929, ds006377, ds007420, rest_movie_working_memory
from datasets.bids import subject_numbers
from datasets.imu import IMUMotionConfig
from simulation.randomized import RandomizedSimulationConfig
from simulation.run import BROAD_MOTION, SHARED_MOTION, RunSimulationConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str = "benchmark_v1"
    paths: PathsConfig = field(default_factory=PathsConfig)
    subjects: tuple[int, ...] = ds007420.TEST_SUBJECTS
    sampling_rate_hz: float = ds007420.SAMPLING_RATE_HZ
    skip_leading_samples: int = 19
    artifact_dilation_samples: int = 19
    random_seed: int = 123
    background_preprocessing: PreprocessingConfig = field(
        default_factory=PreprocessingConfig
    )
    simulation: RandomizedSimulationConfig = field(
        default_factory=RandomizedSimulationConfig
    )
    motion_pattern: str = ds007420.MOTION_PATTERN
    motion_window_sec: tuple[float, float] = ds007420.MOTION_WINDOW_SEC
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

    def check_split(
        self, raw_data_dir: Path, subjects: Iterable[int],
        dataset: str = ds007420.NAME,
    ) -> None:
        """Prevent benchmark subjects from appearing in training or validation."""
        root = self.paths.dataset_root(dataset)
        same_openneuro_id = (
            root.name.startswith("ds")
            and root.name[2:].isdecimal()
            and raw_data_dir.name == root.name
        )
        if raw_data_dir.resolve() != root.resolve() and not same_openneuro_id:
            return
        test_subjects = self.test_subjects(dataset, raw_data_dir)
        if overlap := sorted(set(test_subjects).intersection(subjects)):
            raise ValueError(
                f"{self.name} test subjects {overlap} are in the training or "
                f"validation split for {raw_data_dir}. Keep them in the test split."
            )

    def test_subjects(self, dataset: str, root: Path) -> tuple[int, ...]:
        """Return the held-out subjects for a benchmark dataset."""
        return self.subjects if dataset == ds007420.NAME else ()


@dataclass(frozen=True)
class BenchmarkV2Config(BenchmarkConfig):
    name: str = "benchmark_v2"

    def test_subjects(self, dataset: str, root: Path) -> tuple[int, ...]:
        if dataset == ds006377.NAME:
            from training.splits import split_ds006377

            return tuple(map(int, split_ds006377(root).test_subjects))
        if dataset == ds005929.NAME:
            return subject_numbers(root)
        return super().test_subjects(dataset, root)


@dataclass(frozen=True)
class BenchmarkV3Config(BenchmarkV2Config):
    name: str = "benchmark_v3"
    simulation: RunSimulationConfig = SHARED_MOTION


@dataclass(frozen=True)
class BenchmarkV4Config(BenchmarkV3Config):
    name: str = "benchmark_v4"
    simulation: RunSimulationConfig = BROAD_MOTION


@dataclass(frozen=True)
class BenchmarkV5Config(BenchmarkV4Config):
    name: str = "benchmark_v5"


@dataclass(frozen=True)
class BenchmarkV6Config(BenchmarkV5Config):
    name: str = "benchmark_v6"
    imu_motion: IMUMotionConfig = field(default_factory=IMUMotionConfig)

    def test_subjects(self, dataset: str, root: Path) -> tuple[int, ...]:
        if dataset == rest_movie_working_memory.NAME:
            from training.splits import split_rest_movie_working_memory

            return tuple(map(int, split_rest_movie_working_memory(root).test_subjects))
        return super().test_subjects(dataset, root)

    def v5_config(self) -> BenchmarkV5Config:
        """Reuse the v5 inputs, settings, and cache for the inherited tests."""
        settings = {
            item.name: getattr(self, item.name) for item in fields(BenchmarkV5Config)
        }
        settings["name"] = BENCHMARK_V5.name
        return BenchmarkV5Config(**settings)


@dataclass(frozen=True)
class BenchmarkV7Config(BenchmarkV6Config):
    name: str = "benchmark_v7"
    min_clean_stretch_sec: float = 60

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isfinite(self.min_clean_stretch_sec) or self.min_clean_stretch_sec <= 0:
            raise ValueError("The minimum clean stretch must be finite and positive.")

    def v6_config(self) -> BenchmarkV6Config:
        """Reuse v6 settings and inputs for natural motion."""
        settings = {
            item.name: getattr(self, item.name) for item in fields(BenchmarkV6Config)
        }
        settings["name"] = BENCHMARK_V6.name
        return BenchmarkV6Config(**settings)


BENCHMARK_V1 = BenchmarkConfig()
BENCHMARK_V2 = BenchmarkV2Config()
BENCHMARK_V3 = BenchmarkV3Config()
BENCHMARK_V4 = BenchmarkV4Config()
BENCHMARK_V5 = BenchmarkV5Config()
BENCHMARK_V6 = BenchmarkV6Config()
BENCHMARK_V7 = BenchmarkV7Config()
BENCHMARKS = {
    config.name: config
    for config in (
        BENCHMARK_V1, BENCHMARK_V2, BENCHMARK_V3,
        BENCHMARK_V4, BENCHMARK_V5, BENCHMARK_V6, BENCHMARK_V7,
    )
}


def benchmark_settings(config: BenchmarkConfig) -> dict[str, object]:
    """Serialize settings while preserving published benchmark defaults."""
    settings = asdict(config)
    if config.simulation.artifact_rate_scale_range == (1.0, 1.0):
        settings["simulation"].pop("artifact_rate_scale_range")
    if (
        isinstance(config, BenchmarkV3Config)
        and not isinstance(config, BenchmarkV4Config)
        and not config.simulation.artifact_wavelength_pairs
    ):
        settings["simulation"].pop("artifact_wavelength_pairs")
    return settings
