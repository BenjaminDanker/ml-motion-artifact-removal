"""The original resting-state and induced-motion recordings."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from datasets.bids import RunPath, event_columns, find_runs

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording

NAME = "ds007420"
REST_PATTERN = "*task-Rest*_nirs.snirf"
MOTION_PATTERN = "*task-Motion_nirs.snirf"
MOTION_WINDOW_SEC = (-1, 6)
TEST_SUBJECTS = (171, 182)
SAMPLING_RATE_HZ = 1 / 0.114688
RECORDING_FOLDERS = ("nirs", "ses-*/nirs")


def rest_runs(
    root: Path, subjects: Sequence[int] | None = None, pattern: str = REST_PATTERN
) -> list[RunPath]:
    """Discover the Rest and Resting runs."""
    return find_runs(root, RECORDING_FOLDERS, pattern, subjects)


def motion_runs(
    root: Path, subjects: Sequence[int], pattern: str = MOTION_PATTERN
) -> list[RunPath]:
    """Discover the induced-motion runs."""
    return find_runs(root, RECORDING_FOLDERS, pattern, subjects)


def rest_block(recording: "Recording") -> tuple[float, float] | None:
    """Use the first embedded stimulus in native time units, if present."""
    if recording.stim.empty:
        return None
    rest = recording.stim.iloc[0]
    return rest.onset, rest.onset + rest.duration


def motion_onsets(path: Path) -> np.ndarray:
    """Read the legacy movement onsets in seconds."""
    onsets = event_columns(path, "onset")[:, 0]
    if not onsets.size:
        raise ValueError(f"Expected at least one finite event onset in {path}.")
    return onsets
