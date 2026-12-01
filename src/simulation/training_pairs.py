"""Assemble and store paired clean and noisy signals and their provenance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from preprocessing.dataset_loading import RestingRun


@dataclass(frozen=True)
class TrainingPairs:
    """Signal matrices with one row per channel and provenance for each row."""

    time: np.ndarray
    clean_signals: np.ndarray
    noisy_signals: np.ndarray
    artifact_event_mask: np.ndarray
    subject_numbers: np.ndarray
    run_numbers: np.ndarray
    channel_numbers: np.ndarray


def build_training_pairs(
    runs: Sequence[RestingRun],
    hrf: np.ndarray,
    simulations: Sequence[tuple[np.ndarray, np.ndarray]],
) -> TrainingPairs:
    """Stack signals in run order and number the surviving channels from 1."""
    channel_counts = [run.hbo.shape[1] for run in runs]
    clean = np.concatenate([run.hbo.T for run in runs], axis=0) + hrf
    noisy = clean + np.concatenate([artifact.T for artifact, _ in simulations], axis=0)
    return TrainingPairs(
        time=runs[0].time,
        clean_signals=clean,
        noisy_signals=noisy,
        artifact_event_mask=np.concatenate([mask.T for _, mask in simulations], axis=0),
        subject_numbers=np.repeat([run.subject_number for run in runs], channel_counts),
        run_numbers=np.repeat([run.run_number for run in runs], channel_counts),
        channel_numbers=np.concatenate(
            [np.arange(1, count + 1) for count in channel_counts]
        ),
    )


def save_training_pairs(pairs: TrainingPairs, path: Path) -> None:
    """Save training pairs and per-signal metadata as a NumPy archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        time=pairs.time,
        clean_signals=pairs.clean_signals,
        noisy_signals=pairs.noisy_signals,
        artifact_event_mask=pairs.artifact_event_mask,
        subject_numbers=pairs.subject_numbers,
        run_numbers=pairs.run_numbers,
        channel_numbers=pairs.channel_numbers,
    )


def load_training_pairs(path: Path) -> TrainingPairs:
    """Load the signal arrays and metadata from a NumPy archive."""
    with np.load(path) as arrays:
        if "artifact_event_mask" not in arrays.files:
            raise ValueError(
                f"Training pairs at {path} lack artifact event masks. "
                "Rerun preparation for this version to regenerate them."
            )
        return TrainingPairs(
            time=arrays["time"],
            clean_signals=arrays["clean_signals"],
            noisy_signals=arrays["noisy_signals"],
            artifact_event_mask=arrays["artifact_event_mask"],
            subject_numbers=arrays["subject_numbers"],
            run_numbers=arrays["run_numbers"],
            channel_numbers=arrays["channel_numbers"],
        )
