"""NIRx resting blocks recorded between two BIDS event markers."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from datasets.bids import RunPath, event_columns, events_path, find_runs

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording

NAME = "ds006377"
SPLIT_SEED = 43


def rest_runs(root: Path, subjects: Sequence[int] | None = None) -> list[RunPath]:
    """Discover the four resting tasks per subject."""
    return find_runs(
        root, "nirs", "sub-*_task-00[1-4]Resting[LR]H_run-*_nirs.snirf", subjects
    )


def rest_block(path: Path) -> tuple[float, float] | None:
    """Return the first two markers in chronological order, in seconds."""
    sidecar = events_path(path)
    if not sidecar.is_file():
        return None
    onsets = np.sort(event_columns(sidecar, "onset")[:, 0])
    if onsets.size < 2:
        return None
    return float(onsets[0]), float(onsets[1])


def rest_blocks(runs: Sequence[RunPath]) -> dict[Path, tuple[float, float]]:
    """Collect usable rest blocks and count runs without two markers."""
    blocks = {}
    for _, _, path in runs:
        if (block := rest_block(path)) is not None:
            blocks[path] = block
    if skipped := len(runs) - len(blocks):
        warnings.warn(
            f"{NAME}: skipped {skipped} of {len(runs)} resting runs with fewer "
            "than two event markers.",
            stacklevel=2,
        )
    return blocks


def read_recording(path: Path) -> "Recording":
    """Read NIRx data, repairing the alternate export used for subject 400."""
    from datasets.snirf import read_with_empty_landmark_fix

    recording = read_with_empty_landmark_fix(path)
    if recording.meta_data["TimeUnit"] == "unknown":
        recording.meta_data["TimeUnit"] = "s"
    return recording
