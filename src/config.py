"""Data paths and parameters for the motion-artifact removal pipeline."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
TRAINING_PAIRS_FILE = PROCESSED_DATA_DIR / "training_pairs.npz"
DATA_SPLIT_FILE = PROCESSED_DATA_DIR / "data_split.npz"
MODEL_FILE = REPO_ROOT / "models" / "lstm_denoiser.pt"
RESULTS_DIR = REPO_ROOT / "results"


@dataclass(frozen=True)
class PathsConfig:
    raw_data_dir: Path = REPO_ROOT / "data" / "raw" / "ds007420"
    hbo_file: Path = PROCESSED_DATA_DIR / "resting_state_hbo.npz"
    training_pairs_file: Path = TRAINING_PAIRS_FILE
    results_dir: Path = RESULTS_DIR


@dataclass(frozen=True)
class PreprocessingConfig:
    run_file_pattern: str = "*task-Rest*_nirs.snirf"
    intensity_range: tuple[float, float] = (0, 1e7)
    snr_threshold: float = 5
    source_detector_range_mm: tuple[float, float] = (15, 45)
    spline_p: float = 0.99
    spline_frame_size_sec: float = 10
    bandpass_hz: tuple[float, float] = (0, 0.5)  # high-pass, low-pass
    partial_pathlength_factors: tuple[float, float] = (1, 1)
    target_sampling_rate_hz: float | None = None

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
class PreparationConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    hrf: HrfConfig = field(default_factory=HrfConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    random_seed: int = 42
    rerun_preprocessing: bool = True
    show_plots: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    training_pairs_file: Path = TRAINING_PAIRS_FILE
    data_split_file: Path = DATA_SPLIT_FILE
    model_file: Path = MODEL_FILE
    results_dir: Path = RESULTS_DIR

    random_seed: int = 42
    train_fraction: float = 0.8
    val_fraction: float = 0.1  # held-out test subjects get the remainder

    window_size: int = 20
    hidden_size: int = 64
    batch_size: int = 512
    learning_rate: float = 1e-3
    num_epochs: int = 10
    num_workers: int = field(default_factory=lambda: min(8, os.cpu_count() or 1))

    device: Literal["cpu", "cuda", "auto"] = "auto"
    show_plots: bool = False


@dataclass(frozen=True)
class EvaluationConfig:
    training_pairs_file: Path = TRAINING_PAIRS_FILE
    data_split_file: Path = DATA_SPLIT_FILE
    model_file: Path = MODEL_FILE
    denoised_test_file: Path = PROCESSED_DATA_DIR / "lstm_denoised_test.npz"
    results_dir: Path = RESULTS_DIR

    inference_batch_size: int = 8192
    device: Literal["cpu", "cuda", "auto"] = "auto"
    show_plots: bool = False


@dataclass(frozen=True)
class DenoisingConfig:
    model_file: Path = MODEL_FILE
    output_dir: Path = RESULTS_DIR / "denoised"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    inference_batch_size: int = 8192
    device: Literal["cpu", "cuda", "auto"] = "auto"
    show_plots: bool = False
