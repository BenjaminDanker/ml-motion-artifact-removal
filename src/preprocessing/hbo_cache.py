"""Save and load resting-state hemoglobin runs."""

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
        ragged = len(set(lengths)) != 1
        if ragged:
            arrays["lengths"] = lengths
        times = [run.time for run in runs]
        arrays["time"] = np.concatenate(times) if ragged else np.stack(times)
        for name in ("hbo", "hbr"):
            values = [getattr(run, name) for run in runs]
            if all(value is not None for value in values):
                arrays[name] = (
                    np.concatenate([value.ravel() for value in values]) if ragged
                    else np.concatenate(values, axis=1)
                )
        for field, key in (
            ("channel_labels", "channel_labels"),
            ("wavelengths", "wavelengths"),
            ("dataset", "datasets"),
        ):
            values = [getattr(run, field) for run in runs]
            if all(value is not None for value in values):
                arrays[key] = (
                    np.concatenate(values) if field == "channel_labels"
                    else np.asarray(values)
                )
        np.savez(temporary_path, **arrays)
        temporary_path.replace(path)


def _split_rows(
    values: np.ndarray, counts: np.ndarray, lengths: np.ndarray | None,
) -> list[np.ndarray]:
    if lengths is None:
        return np.split(values, np.cumsum(counts)[:-1], axis=1)
    return [
        row.reshape(length, count)
        for row, length, count in zip(
            np.split(values, np.cumsum(lengths * counts)[:-1]),
            lengths, counts, strict=True,
        )
    ]


def load_hbo_cache(path: Path) -> list[RestingRun]:
    """Load runs on the exact time grid saved in the cache."""
    with np.load(path) as arrays:
        counts = arrays["channel_counts"]
        time_by_run = arrays["time"]
        lengths = arrays.get("lengths")
        if lengths is not None:
            time_by_run = np.split(time_by_run, np.cumsum(lengths)[:-1])
        hbo = _split_rows(arrays["hbo"], counts, lengths)
        hbr = _split_rows(arrays["hbr"], counts, lengths) if "hbr" in arrays else (
            [None] * counts.size
        )
        labels = (
            np.split(arrays["channel_labels"], np.cumsum(counts)[:-1])
            if "channel_labels" in arrays else [None] * counts.size
        )
        return [
            RestingRun(int(subject), int(run), time, oxygenated, reduced, label, wave,
                       dataset)
            for subject, run, time, oxygenated, reduced, label, wave, dataset in zip(
                arrays["subject_numbers"],
                arrays["run_numbers"],
                time_by_run,
                hbo, hbr, labels,
                arrays.get("wavelengths", [None] * counts.size),
                arrays.get("datasets", [None] * counts.size),
                strict=True,
            )
        ]
