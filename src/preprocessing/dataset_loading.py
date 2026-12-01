"""Load resting-state runs and align them on a shared time grid."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from config import PreprocessingConfig
from preprocessing.hbo_conversion import convert_run_to_hbo
from preprocessing.resampling import interpolate_hbo, uniform_time_grid


@dataclass(frozen=True)
class RestingRun:
    """Time in seconds and HbO in M·mm with shape (samples, channels)."""

    subject_number: int
    run_number: int
    time: np.ndarray
    hbo: np.ndarray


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
        aligned.append(replace(run, time=time, hbo=hbo))
    return aligned


def find_run_paths(
    raw_data_dir: Path, pattern: str, subjects_to_keep: Sequence[int] | None = None
) -> list[tuple[int, int, Path]]:
    """Find recordings in numeric subject order and number runs per subject."""
    subjects = sorted(
        (int(folder.name[4:]), folder)
        for folder in raw_data_dir.glob("sub-*")
        if folder.is_dir() and folder.name[4:].isdecimal()
    )
    return [
        (subject, run, path)
        for subject, folder in subjects
        if subjects_to_keep is None or subject in subjects_to_keep
        for run, path in enumerate(sorted((folder / "nirs").glob(pattern)), start=1)
    ]


def load_resting_state_runs(
    raw_data_dir: Path,
    config: PreprocessingConfig = PreprocessingConfig(),
    *,
    subjects: Sequence[int] | None = None,
    conversion_seconds: dict[tuple[int, int], float] | None = None,
) -> list[RestingRun]:
    """Convert runs in numeric subject order and align their time grids."""
    runs = []
    for subject, run, path in find_run_paths(raw_data_dir, config.run_file_pattern, subjects):
        start = perf_counter()
        converted = convert_run_to_hbo(path, config)
        if conversion_seconds is not None:
            conversion_seconds[subject, run] = perf_counter() - start
        if converted is not None:
            time, hbo = converted
            runs.append(RestingRun(subject, run, time, hbo))

    if not runs:
        raise ValueError(
            f"No usable resting-state runs in {raw_data_dir} "
            f"matching sub-<N>/nirs/{config.run_file_pattern}."
        )
    return align_runs(runs, config.target_sampling_rate_hz, config.bandpass_hz[1])
