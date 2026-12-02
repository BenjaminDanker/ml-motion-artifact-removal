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
    hbr: np.ndarray | None = None
    datasets: np.ndarray | None = None
    run_numbers: np.ndarray | None = None
    channel_labels: np.ndarray | None = None
    wavelengths: np.ndarray | None = None


@dataclass(frozen=True)
class RaggedBackground:
    """Concatenated chromophore rows with common offsets and run membership."""

    signals: np.ndarray
    offsets: np.ndarray
    subject_numbers: np.ndarray
    datasets: np.ndarray
    sampling_rate_hz: float
    hbr: np.ndarray | None = None
    run_numbers: np.ndarray | None = None
    channel_labels: np.ndarray | None = None
    wavelengths: np.ndarray | None = None

    def crop_run(
        self, dataset: str, subject: int, run: int, start: int, length: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return HbO, HbR, labels and wavelengths for a common run crop."""
        if (
            self.hbr is None or self.run_numbers is None
            or self.channel_labels is None or self.wavelengths is None
        ):
            raise ValueError("Prepare the background again to get HbR and run metadata.")
        rows = np.flatnonzero(
            (self.datasets == dataset)
            & (self.subject_numbers == subject)
            & (self.run_numbers == run)
        )
        if not rows.size:
            raise ValueError(f"No background run {run} for {dataset} subject {subject}.")
        if start < 0 or length < 1 or np.any(
            start + length > self.offsets[rows + 1] - self.offsets[rows]
        ):
            raise ValueError("The crop must fit within the run.")
        indices = self.offsets[rows, None] + start + np.arange(length)
        return (
            self.signals[indices], self.hbr[indices], self.channel_labels[rows],
            self.wavelengths[rows[0]],
        )


Background = BackgroundSignals | RaggedBackground


def save_background(background: Background, path: Path) -> None:
    """Save the time grid, signal rows, and their subjects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        arrays = {
            key: value for key, value in vars(background).items() if value is not None
        }
        np.savez(temporary_path, **arrays)
        temporary_path.replace(path)


def load_background(path: Path) -> Background:
    """Load prepared background signals with their original row order."""
    with np.load(path) as arrays:
        if "offsets" in arrays:
            return RaggedBackground(
                arrays["signals"], arrays["offsets"], arrays["subject_numbers"],
                arrays["datasets"], float(arrays["sampling_rate_hz"]),
                hbr=arrays.get("hbr"),
                run_numbers=arrays.get("run_numbers"),
                channel_labels=arrays.get("channel_labels"),
                wavelengths=arrays.get("wavelengths"),
            )
        return BackgroundSignals(**arrays)
