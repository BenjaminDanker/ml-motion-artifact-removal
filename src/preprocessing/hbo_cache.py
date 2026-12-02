"""Save and load aligned resting-state HbO runs."""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.dataset_loading import RestingRun


def save_hbo_cache(path: Path, runs: Sequence[RestingRun]) -> None:
    """Save aligned or variable-length runs with their subject and run numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        arrays = dict(
            channel_counts=[run.hbo.shape[1] for run in runs],
            subject_numbers=[run.subject_number for run in runs],
            run_numbers=[run.run_number for run in runs],
        )
        lengths = [run.time.size for run in runs]
        if len(set(lengths)) == 1:
            np.savez(
                temporary_path,
                time=np.stack([run.time for run in runs]),
                hbo=np.concatenate([run.hbo for run in runs], axis=1),
                **arrays,
            )
        else:
            np.savez(
                temporary_path,
                time=np.concatenate([run.time for run in runs]),
                hbo=np.concatenate([run.hbo.ravel() for run in runs]),
                lengths=lengths,
                **arrays,
            )
        temporary_path.replace(path)


def load_hbo_cache(path: Path) -> list[RestingRun]:
    """Load runs on the exact time grid saved in the cache."""
    with np.load(path) as arrays:
        counts = arrays["channel_counts"]
        time_by_run = arrays["time"]
        hbo = arrays["hbo"]
        if "lengths" in arrays:
            lengths = arrays["lengths"]
            time_by_run = np.split(time_by_run, np.cumsum(lengths)[:-1])
            values = np.split(hbo, np.cumsum(lengths * counts)[:-1])
            hbo_by_run = [
                row.reshape(length, count)
                for row, length, count in zip(values, lengths, counts, strict=True)
            ]
        else:
            hbo_by_run = np.split(hbo, np.cumsum(counts)[:-1], axis=1)
        return [
            RestingRun(int(subject), int(run), time, hbo)
            for subject, run, time, hbo in zip(
                arrays["subject_numbers"],
                arrays["run_numbers"],
                time_by_run,
                hbo_by_run,
                strict=True,
            )
        ]
