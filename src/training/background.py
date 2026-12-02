"""Store preprocessed background rows for on-the-fly simulation."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class BackgroundSignals:
    """Aligned resting HbO in (signals, samples) order with row subjects."""

    time: np.ndarray
    signals: np.ndarray
    subject_numbers: np.ndarray


@dataclass(frozen=True)
class RaggedBackground:
    """Concatenated HbO rows with sample offsets and dataset-local subjects."""

    signals: np.ndarray
    offsets: np.ndarray
    subject_numbers: np.ndarray
    datasets: np.ndarray
    sampling_rate_hz: float


Background = BackgroundSignals | RaggedBackground


def save_background(background: Background, path: Path) -> None:
    """Save the time grid, signal rows, and their subjects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        np.savez(temporary_path, **vars(background))
        temporary_path.replace(path)


def load_background(path: Path) -> Background:
    """Load prepared background signals with their original row order."""
    with np.load(path) as arrays:
        if "offsets" in arrays:
            return RaggedBackground(
                arrays["signals"], arrays["offsets"], arrays["subject_numbers"],
                arrays["datasets"], float(arrays["sampling_rate_hz"]),
            )
        return BackgroundSignals(**arrays)
