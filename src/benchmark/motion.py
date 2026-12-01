"""Load real-motion benchmark runs and construct their scoring windows."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark.settings import BenchmarkConfig
from config import PreprocessingConfig
from preprocessing.dataset_loading import find_run_paths
from preprocessing.hbo_conversion import convert_recording_to_hbo
from preprocessing.resampling import interpolate_hbo, uniform_time_grid


@dataclass(frozen=True)
class MotionRun:
    subject: int
    run: int
    recording_path: Path
    events_path: Path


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


def find_motion_runs(config: BenchmarkConfig) -> list[MotionRun]:
    """Find the motion runs and their matching BIDS events files."""
    runs = []
    for subject, run, path in find_run_paths(
        config.paths.raw_data_dir, config.motion_pattern, config.subjects
    ):
        events_path = path.with_name(path.stem.removesuffix("_nirs") + "_events.tsv")
        if not events_path.is_file():
            raise FileNotFoundError(f"Missing motion events file {events_path}.")
        runs.append(MotionRun(subject, run, path, events_path))
    config.require_subjects((run.subject for run in runs), "motion recordings")
    return runs


def movement_masks(
    time: np.ndarray, onsets: np.ndarray, window: tuple[float, float], margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mark movement windows and samples farther than the margin from them."""
    movement = np.zeros(time.size, dtype=bool)
    quiet = np.ones_like(movement)
    for onset in onsets:
        start, stop = onset + window[0], onset + window[1]
        movement |= (time >= start) & (time <= stop)
        quiet &= (time < start - margin) | (time > stop + margin)
    return movement, quiet


def _read_onsets(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        try:
            onsets = np.array([float(row["onset"]) for row in rows])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Expected numeric event onsets in {path}.") from error
    if not onsets.size or not np.isfinite(onsets).all():
        raise ValueError(f"Expected at least one finite event onset in {path}.")
    return onsets


def load_motion_recording(
    run: MotionRun, config: BenchmarkConfig, preprocessing: PreprocessingConfig
) -> MotionRecording:
    """Preprocess the full recording for the reference and the method input."""
    path = run.recording_path
    reference = convert_recording_to_hbo(path, config.motion_reference_preprocessing)
    if preprocessing == config.motion_reference_preprocessing:
        preprocessed = reference
    else:
        preprocessed = convert_recording_to_hbo(path, preprocessing)
    if reference is None or preprocessed is None:
        raise ValueError(f"No channels survived benchmark preprocessing in {path}.")

    reference_time, reference_hbo, labels = reference
    input_time, input_hbo, input_labels = preprocessed
    if not np.array_equal(labels, input_labels):
        raise ValueError(
            f"Benchmark reference and method channel labels differ in {path}."
        )

    time = uniform_time_grid(reference_time[-1], config.sampling_rate_hz)
    onsets = _read_onsets(run.events_path)
    movement, quiet = movement_masks(
        time, onsets, config.motion_window_sec, config.quiet_margin_sec
    )
    return MotionRecording(
        time,
        labels,
        interpolate_hbo(reference_time, reference_hbo, time).T,
        interpolate_hbo(input_time, input_hbo, time).T,
        onsets,
        movement,
        quiet,
    )
