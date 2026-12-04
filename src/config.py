"""Data paths and parameters for the motion-artifact removal pipeline."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal

from datasets import ds007420
from datasets.bids import file_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
Device = Literal["cpu", "cuda", "auto"]


@dataclass(frozen=True)
class PathsConfig:
    raw_data_dir: Path = REPO_ROOT / "data" / "raw" / ds007420.NAME
    processed_root: Path = PROCESSED_DATA_DIR
    results_root: Path = RESULTS_DIR

    def dataset_root(self, name: str) -> Path:
        """Locate the original dataset or a sibling under the raw data root."""
        if name == ds007420.NAME:
            return self.raw_data_dir
        return self.raw_data_dir.with_name(name)


@dataclass(frozen=True)
class PreprocessingConfig:
    run_file_pattern: str = ds007420.REST_PATTERN
    intensity_range: tuple[float, float] = (0, 1e7)
    snr_threshold: float = 5
    source_detector_range_mm: tuple[float, float] = (15, 45)
    spline_p: float = 0.99
    spline_frame_size_sec: float = 10
    bandpass_hz: tuple[float, float] = (0, 0.5)  # high-pass, low-pass
    partial_pathlength_factors: tuple[float, float] = (1, 1)
    target_sampling_rate_hz: float | None = None
    apply_splinesg: bool = True

    def __post_init__(self) -> None:
        if tuple(self.partial_pathlength_factors) != (1, 1):
            raise ValueError("HbO in M·mm requires unit pathlength factors (1, 1).")


@dataclass(frozen=True)
class HrfConfig:
    amplitude: float = 2e-6 * 30  # M·mm
    first_onset_sec: float = 5
    block_period_sec: float = 20


@dataclass(frozen=True)
class ArtifactConfig:
    amplitude: float = 5 * HrfConfig.amplitude
    spikes_per_channel: int = 10
    spike_max_decay_sec: float = 1.5
    shifts_per_channel: int = 5
    shift_ramp_range_sec: tuple[float, float] = (0.25, 1.5)


@dataclass(frozen=True)
class SubjectSplitConfig:
    train_fraction: float = 0.8
    val_fraction: float = 0.1  # held-out test subjects get the remainder
    random_seed: int = 42


@dataclass(frozen=True)
class PreparationConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    hrf: HrfConfig = field(default_factory=HrfConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    random_seed: int = 42
    split: SubjectSplitConfig = field(default_factory=SubjectSplitConfig)
    rerun_preprocessing: bool = False
    show_plots: bool = False

    @property
    def hbo_cache_file(self) -> Path:
        """Identify the aligned HbO cache by dataset, recordings and settings.

        Adding, removing or replacing a matched recording changes the key.
        """
        raw_data_dir = self.paths.raw_data_dir.resolve()
        runs = ds007420.rest_runs(
            raw_data_dir, pattern=self.preprocessing.run_file_pattern
        )
        recordings = file_manifest(raw_data_dir, sorted(path for _, _, path in runs))
        settings = json.dumps(
            {
                "raw_data_dir": str(raw_data_dir),
                "recordings": recordings,
                **asdict(self.preprocessing),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        preprocessing_id = hashlib.sha256(settings.encode()).hexdigest()[:12]
        return (
            self.paths.processed_root
            / "hbo"
            / f"{self.paths.raw_data_dir.name}-{preprocessing_id}.npz"
        )


@dataclass(frozen=True)
class TrainingConfig:
    random_seed: int = 42
    batch_size: int = 512
    learning_rate: float = 1e-3
    num_epochs: int = 10
    num_workers: int = field(default_factory=lambda: min(8, os.cpu_count() or 1))

    device: Device = "auto"
    show_plots: bool = False


@dataclass(frozen=True)
class LSTMTrainingConfig(TrainingConfig):
    window_size: int = 20
    hidden_size: int = 64


@dataclass(frozen=True)
class ArtifactBankConfig:
    """Selection threshold and fraction of artifact events drawn from the bank."""

    power_factor: float = 4
    fraction: float = 0.5

    def __post_init__(self) -> None:
        if not isfinite(self.power_factor) or self.power_factor < 0:
            raise ValueError("Artifact bank power factor must be finite and nonnegative.")
        if not 0 <= self.fraction <= 1:
            raise ValueError("The artifact bank fraction must be between 0 and 1.")


@dataclass(frozen=True)
class SequenceTrainingConfig:
    random_seed: int = 42
    validation_seed: int = 7
    crop_length: int = 512
    batch_size: int = 64
    scale: float = 1e-4  # M·mm per network unit
    artifact_lowpass_probability: float = 0.5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_steps: int = 8000
    validation_interval: int = 200
    validation_batches: int = 8
    device: Device = "auto"
    show_plots: bool = False
    cosine_warmup_steps: int | None = None
    cosine_min_learning_rate: float = 1e-5
    step_seeded_batches: bool = False


@dataclass(frozen=True)
class InferenceConfig:
    inference_batch_size: int = 8192
    device: Device = "auto"
    show_plots: bool = False


@dataclass(frozen=True)
class DenoisingConfig(InferenceConfig):
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)


CLASSICAL_DENOISING = DenoisingConfig(
    preprocessing=PreprocessingConfig(apply_splinesg=False)
)
