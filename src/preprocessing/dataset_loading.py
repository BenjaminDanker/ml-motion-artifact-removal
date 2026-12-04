"""Load resting-state runs and align them on a shared time grid."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from config import PreprocessingConfig
from datasets import ds006377, ds007420, rest_movie_working_memory
from datasets.bids import RunPath, events_path
from preprocessing.hbo_conversion import convert_run_to_hemoglobin
from preprocessing.resampling import interpolate_hbo, uniform_time_grid


@dataclass(frozen=True)
class RestingRun:
    """Time in seconds and hemoglobin in M·mm (samples, channels)."""

    subject_number: int
    run_number: int
    time: np.ndarray
    hbo: np.ndarray
    hbr: np.ndarray | None = None
    channel_labels: np.ndarray | None = None
    wavelengths: np.ndarray | None = None
    dataset: str | None = None


def rest_run_paths(
    dataset: str, root: Path, config: PreprocessingConfig,
    subjects: Sequence[int] | None = None,
) -> list[RunPath]:
    """Discover runs with the dataset's resting-task rule."""
    if dataset == ds007420.NAME:
        return ds007420.rest_runs(root, subjects, config.run_file_pattern)
    if dataset == ds006377.NAME:
        return ds006377.rest_runs(root, subjects)
    if dataset == rest_movie_working_memory.NAME:
        return rest_movie_working_memory.rest_runs(root, subjects)
    raise ValueError(f"Unknown resting dataset {dataset!r}.")


def rest_input_paths(dataset: str, runs: Sequence[RunPath]) -> list[Path]:
    """Include event sidecars when they determine the rest block."""
    paths = [path for _, _, path in runs]
    if dataset == ds006377.NAME:
        paths.extend(
            sidecar for _, _, path in runs if (sidecar := events_path(path)).is_file()
        )
    return paths


def align_runs(
    runs: Sequence[RestingRun],
    target_sampling_rate_hz: float | None = None,
    low_pass_hz: float = 0,
) -> list[RestingRun]:
    """Interpolate on the shared span, starting at each run's first sample.

    Linear interpolation has no anti-aliasing filter, so the target Nyquist
    frequency must not fall below the low-pass cutoff already applied to HbO.
    """
    if not runs:
        raise ValueError("At least one resting-state run is required for alignment.")

    durations = []
    sampling_rates = []
    for run in runs:
        intervals = np.diff(run.time)
        if (
            not intervals.size
            or not np.isfinite(intervals).all()
            or np.any(intervals <= 0)
        ):
            raise ValueError(
                f"Subject {run.subject_number} run {run.run_number} needs at least "
                "two finite, strictly increasing sample times."
            )
        duration = run.time[-1] - run.time[0]
        durations.append(duration)
        sampling_rates.append(intervals.size / duration)

    rate = target_sampling_rate_hz
    if rate is None:
        rate = min(sampling_rates)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("The target sampling rate must be finite and positive.")
    if low_pass_hz and rate / 2 < low_pass_hz:
        raise ValueError(
            f"A {rate:g} Hz grid aliases the {low_pass_hz:g} Hz HbO band; "
            f"use at least {2 * low_pass_hz:g} Hz."
        )

    time = uniform_time_grid(min(durations), rate)
    if time.size < 2:
        raise ValueError("The common time grid must contain at least two samples.")

    aligned = []
    for run in runs:
        source_time = run.time - run.time[0]
        hbo = interpolate_hbo(source_time, run.hbo, time)
        hbr = (
            interpolate_hbo(source_time, run.hbr, time)
            if run.hbr is not None else None
        )
        aligned.append(replace(run, time=time, hbo=hbo, hbr=hbr))
    return aligned


def load_resting_state_runs(
    raw_data_dir: Path,
    config: PreprocessingConfig = PreprocessingConfig(),
    *,
    subjects: Sequence[int] | None = None,
    conversion_seconds: dict[tuple[int, int], float] | None = None,
    dataset: str = ds007420.NAME,
    preserve_lengths: bool = False,
    include_hbr: bool = False,
) -> list[RestingRun]:
    """Convert runs and resample on a shared or per-run time grid."""
    paths = rest_run_paths(dataset, raw_data_dir, config, subjects)
    block_reader = ds007420.rest_block
    if dataset == ds006377.NAME:
        blocks = ds006377.rest_blocks(paths)
        paths = [(subject, run, path) for subject, run, path in paths if path in blocks]
        reader = ds006377.read_recording
    elif dataset == rest_movie_working_memory.NAME:
        blocks = {}
        reader = rest_movie_working_memory.read_recording
        block_reader = rest_movie_working_memory.rest_block
    else:
        blocks = {}
        reader = None

    runs = []
    for subject, run, path in paths:
        start = perf_counter()
        try:
            converted = convert_run_to_hemoglobin(
                path, config, rest_block_sec=blocks.get(path), reader=reader,
                rest_block_reader=block_reader,
            )
        except rest_movie_working_memory.MissingRestBlockError:
            warnings.warn(
                f"Missing Rest stimulus in {path}; skipping run.", stacklevel=2
            )
            continue
        if conversion_seconds is not None:
            conversion_seconds[subject, run] = perf_counter() - start
        if converted is not None:
            runs.append(RestingRun(
                subject, run, converted.time, converted.hbo,
                hbr=converted.hbr if include_hbr else None,
                channel_labels=converted.channel_labels if include_hbr else None,
                wavelengths=converted.wavelengths if include_hbr else None,
                dataset=dataset if include_hbr else None,
            ))

    if not runs:
        if dataset == ds007420.NAME:
            raise ValueError(
                f"No usable resting-state runs in {raw_data_dir} "
                f"matching sub-<N>/nirs/{config.run_file_pattern}."
            )
        raise ValueError(f"No usable resting-state runs in {raw_data_dir}.")
    rate, low_pass = config.target_sampling_rate_hz, config.bandpass_hz[1]
    if preserve_lengths:
        return [align_runs([run], rate, low_pass)[0] for run in runs]
    return align_runs(runs, rate, low_pass)
