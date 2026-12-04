"""Rest and movie runs with synchronized head-motion recordings."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from datasets.bids import RunPath, find_runs

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording

NAME = "rest_movie_working_memory"
SPLIT_SEED = 44


class MissingRestBlockError(ValueError):
    """The rest recording lacks an embedded Rest stimulus."""


def _runs(root: Path, task: str, subjects: Sequence[int] | None) -> list[RunPath]:
    return [
        (subject, int(path.stem.rsplit("_", 2)[1][4:]), path)
        for subject, _, path in find_runs(
            root, "nirs", f"sub-*_task-{task}_run-[12]_nirs.snirf", subjects
        )
    ]


def rest_runs(root: Path, subjects: Sequence[int] | None = None) -> list[RunPath]:
    """Discover both rest runs per subject."""
    return _runs(root, "RS", subjects)


def movie_runs(root: Path, subjects: Sequence[int] | None = None) -> list[RunPath]:
    """Discover both movies, preserving their viewing order numbers."""
    return sorted(_runs(root, "M1CC1", subjects) + _runs(root, "M2HO1", subjects))


def rest_block(recording: "Recording") -> tuple[float, float]:
    """Return the embedded Rest block in native time units."""
    rest = recording.stim[recording.stim.trial_type.str.casefold() == "rest"]
    if rest.empty:
        raise MissingRestBlockError(f"Missing Rest stimulus for {NAME}.")
    first = rest.iloc[0]
    return float(first.onset), float(first.onset + first.duration)


def read_recording(path: Path) -> "Recording":
    """Read the NIRx SNIRF export."""
    from datasets.snirf import read_with_empty_landmark_fix

    return read_with_empty_landmark_fix(path)
