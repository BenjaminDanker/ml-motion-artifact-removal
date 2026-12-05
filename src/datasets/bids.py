"""Shared helpers for numeric BIDS subjects and event sidecars."""

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

RunPath = tuple[int, int, Path]


def _subject_folders(root: Path) -> list[tuple[int, Path]]:
    return sorted(
        (int(folder.name[4:]), folder)
        for folder in root.glob("sub-*")
        if folder.is_dir() and folder.name[4:].isdecimal()
    )


def subject_numbers(root: Path) -> tuple[int, ...]:
    """Return BIDS subject numbers independently of recording availability."""
    return tuple(number for number, _ in _subject_folders(root))


def find_runs(
    root: Path,
    folder_pattern: str | tuple[str, ...],
    file_pattern: str,
    subjects: Sequence[int] | None = None,
) -> list[RunPath]:
    """Find recordings in numeric subject order and number runs per subject."""
    patterns = (folder_pattern,) if isinstance(folder_pattern, str) else folder_pattern
    return [
        (subject, run, path)
        for subject, folder in _subject_folders(root)
        if subjects is None or subject in subjects
        for run, path in enumerate(
            sorted(
                path for pattern in patterns
                for path in folder.glob(f"{pattern}/{file_pattern}")
            ),
            start=1,
        )
    ]


def events_path(recording: Path) -> Path:
    """Find the BIDS events sidecar for a SNIRF recording."""
    return recording.with_name(
        recording.stem.removesuffix("_nirs") + "_events.tsv"
    )


def file_manifest(
    root: Path, paths: Iterable[Path]
) -> list[tuple[str, int, int]]:
    """Record relative paths, sizes and modification times for cache keys."""
    files = []
    for path in paths:
        stat = path.stat()
        files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    return files


def event_columns(path: Path, *columns: str) -> np.ndarray:
    """Read finite numeric columns from an events TSV in file order."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        try:
            values = np.array(
                [[float(row[key]) for key in columns] for row in rows]
            ).reshape(-1, len(columns))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Expected numeric {', '.join(columns)} in {path}."
            ) from error
    if not np.isfinite(values).all():
        raise ValueError(f"Expected finite {', '.join(columns)} in {path}.")
    return values
