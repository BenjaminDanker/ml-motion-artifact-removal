"""Load real-motion benchmark runs and construct their scoring windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cedalion import io

from benchmark.settings import (
    BenchmarkConfig, BenchmarkV2Config, BenchmarkV3Config, BenchmarkV7Config,
)
from config import PreprocessingConfig
from datasets import ds005929, ds007420
from datasets.bids import RunPath, events_path
from datasets.imu import recording_motion, resample_motion, within_seconds
from preprocessing.hbo_conversion import convert_recording_to_hemoglobin
from preprocessing.resampling import interpolate_hbo, uniform_time_grid


@dataclass(frozen=True)
class MotionRun:
    subject: int
    run: int
    recording_path: Path
    events_path: Path
    dataset: str = ds007420.NAME


@dataclass(frozen=True)
class MotionRecording:
    """Reference and preprocessed input as (channels, samples)."""

    time: np.ndarray
    channel_labels: np.ndarray
    reference: np.ndarray
    preprocessed: np.ndarray
    onsets: np.ndarray
    movement: np.ndarray
    quiet: np.ndarray


@dataclass(frozen=True)
class ChromophoreMotionRecording(MotionRecording):
    reference_hbr: np.ndarray
    preprocessed_hbr: np.ndarray


@dataclass(frozen=True)
class SensorCheckedMotionRecording(ChromophoreMotionRecording):
    imu_extra_movement: np.ndarray
    imu_available: bool


def find_motion_runs(config: BenchmarkConfig) -> list[MotionRun]:
    """Find the motion runs and their matching BIDS events files."""
    original = ds007420.motion_runs(
        config.paths.raw_data_dir, config.subjects, config.motion_pattern
    )
    config.require_subjects(
        (subject for subject, _, _ in original), "motion recordings"
    )
    runs = _motion_sources(original, ds007420.NAME)
    if isinstance(config, BenchmarkV2Config):
        root = config.paths.dataset_root(ds005929.NAME)
        added = ds005929.motion_runs(root)
        if not added:
            raise FileNotFoundError(f"No motion recordings in {root}.")
        missing = sorted(
            set(config.test_subjects(ds005929.NAME, root))
            - {subject for subject, _, _ in added}
        )
        if missing:
            raise ValueError(f"Missing {ds005929.NAME} motion recordings for {missing}.")
        runs.extend(_motion_sources(added, ds005929.NAME))
    return runs


def _motion_sources(paths: list[RunPath], dataset: str) -> list[MotionRun]:
    runs = []
    for subject, run, path in paths:
        sidecar = events_path(path)
        if not sidecar.is_file():
            raise FileNotFoundError(f"Missing motion events file {sidecar}.")
        runs.append(MotionRun(subject, run, path, sidecar, dataset))
    return runs


def movement_masks(
    time: np.ndarray, onsets: np.ndarray,
    window: tuple[float, float | np.ndarray], margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark movement windows and samples farther than the margin from them."""
    movement = np.zeros(time.size, dtype=bool)
    quiet = np.ones_like(movement)
    starts, stops = onsets + window[0], onsets + window[1]
    for start, stop in zip(starts, stops, strict=True):
        movement |= (time >= start) & (time <= stop)
        quiet &= (time < start - margin) | (time > stop + margin)
    return movement, quiet


def _combine_sensor_mask(
    path: Path, config: BenchmarkV7Config, time: np.ndarray,
    movement: np.ndarray, quiet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Combine event windows with gyroscope motion on the reference grid."""
    recording = io.read_snirf(path)[0]
    native, mask = recording_motion(recording, config.imu_motion, skip_invalid=True)
    if mask is None:
        return movement, quiet, np.zeros_like(movement), False
    target = time + native[0]
    imu_movement = resample_motion(target, native, mask)
    near_imu = within_seconds(target, native[mask], config.quiet_margin_sec)
    return (
        movement | imu_movement, quiet & ~near_imu & ~imu_movement,
        imu_movement & ~movement, True,
    )


def load_motion_recording(
    run: MotionRun, config: BenchmarkConfig, preprocessing: PreprocessingConfig
) -> MotionRecording:
    """Preprocess the full recording for the reference and the method input."""
    path = run.recording_path
    reader = ds005929.read_recording if run.dataset == ds005929.NAME else None
    reference = convert_recording_to_hemoglobin(
        path, config.motion_reference_preprocessing, reader=reader
    )
    if preprocessing == config.motion_reference_preprocessing:
        preprocessed = reference
    else:
        preprocessed = convert_recording_to_hemoglobin(
            path, preprocessing, reader=reader
        )
    if reference is None or preprocessed is None:
        raise ValueError(f"No channels survived benchmark preprocessing in {path}.")

    labels = reference.channel_labels
    if not np.array_equal(labels, preprocessed.channel_labels):
        raise ValueError(
            f"Benchmark reference and method channel labels differ in {path}."
        )

    time = uniform_time_grid(reference.time[-1], config.sampling_rate_hz)
    if run.dataset == ds005929.NAME:
        onsets, durations = ds005929.movement_events(run.events_path)
        movement, quiet = movement_masks(
            time, onsets, (ds005929.MOVEMENT_LEAD_SEC, durations),
            config.quiet_margin_sec,
        )
    else:
        onsets = ds007420.motion_onsets(run.events_path)
        movement, quiet = movement_masks(
            time, onsets, config.motion_window_sec, config.quiet_margin_sec
        )
    sensor_check = None
    if isinstance(config, BenchmarkV7Config) and run.dataset == ds007420.NAME:
        movement, quiet, added, available = _combine_sensor_mask(
            path, config, time, movement, quiet
        )
        sensor_check = added, available
    values = (
        time,
        labels,
        interpolate_hbo(reference.time, reference.hbo, time).T,
        interpolate_hbo(preprocessed.time, preprocessed.hbo, time).T,
        onsets,
        movement,
        quiet,
    )
    if isinstance(config, BenchmarkV3Config):
        chromophores = (
            *values,
            interpolate_hbo(reference.time, reference.hbr, time).T,
            interpolate_hbo(preprocessed.time, preprocessed.hbr, time).T,
        )
        if sensor_check is not None:
            return SensorCheckedMotionRecording(*chromophores, *sensor_check)
        return ChromophoreMotionRecording(*chromophores)
    return MotionRecording(*values)
