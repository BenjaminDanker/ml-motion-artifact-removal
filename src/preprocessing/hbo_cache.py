"""Save and load aligned resting-state HbO runs."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from preprocessing.dataset_loading import RestingRun, align_runs


def save_hbo_cache(path: Path, runs: Sequence[RestingRun]) -> None:
    """Save aligned runs with channel counts and subject and run numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        time=np.stack([run.time for run in runs]),
        hbo=np.concatenate([run.hbo for run in runs], axis=1),
        channel_counts=[run.hbo.shape[1] for run in runs],
        subject_numbers=[run.subject_number for run in runs],
        run_numbers=[run.run_number for run in runs],
    )


def load_hbo_cache(
    path: Path, target_sampling_rate_hz: float | None = None, low_pass_hz: float = 0
) -> list[RestingRun]:
    """Load cached runs and align them to the requested sampling rate."""
    with np.load(path) as arrays:
        boundaries = np.cumsum(arrays["channel_counts"])[:-1]
        hbo_by_run = np.split(arrays["hbo"], boundaries, axis=1)
        runs = [
            RestingRun(int(subject), int(run), time, hbo)
            for subject, run, time, hbo in zip(
                arrays["subject_numbers"],
                arrays["run_numbers"],
                arrays["time"],
                hbo_by_run,
                strict=True,
            )
        ]
    return align_runs(runs, target_sampling_rate_hz, low_pass_hz)
