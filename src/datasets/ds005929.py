"""Yücel induced-motion runs with 10-second BIDS event durations."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from datasets.bids import RunPath, event_columns, find_runs

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording

NAME = "ds005929"
MOVEMENT_LEAD_SEC = -1


def motion_runs(root: Path, subjects: Sequence[int] | None = None) -> list[RunPath]:
    """Discover the first motion run from session one."""
    return find_runs(root, "ses-1/nirs", "*task-MA_run-01_nirs.snirf", subjects)


def movement_events(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read onsets and durations, independent of the text trial labels."""
    events = event_columns(path, "onset", "duration")
    if not events.size or np.any(events[:, 1] < 0):
        raise ValueError(
            f"Expected movement events with nonnegative durations in {path}."
        )
    return events[:, 0], events[:, 1]


def read_recording(path: Path) -> "Recording":
    """Read through a temporary copy with empty landmark datasets removed."""
    from datasets.snirf import read_with_empty_landmark_fix

    recording = read_with_empty_landmark_fix(path)
    # The sample times are in seconds despite the "unknown" SNIRF TimeUnit.
    if recording.meta_data["TimeUnit"] == "unknown":
        recording.meta_data["TimeUnit"] = "s"
    # The geometry values are in cm despite the SNIRF LengthUnit tag.
    recording.geo3d = recording.geo3d * 10
    recording.geo2d = recording.geo2d * 10
    return recording
