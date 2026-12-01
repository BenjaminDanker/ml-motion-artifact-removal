"""Split signal rows by subject and save their assignments."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SignalSplit:
    """Zero-based signal rows and subject numbers for each subset.

    signal_subjects is the subject number of every row the split was made from.
    """

    signal_subjects: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_subjects: np.ndarray
    validation_subjects: np.ndarray
    test_subjects: np.ndarray

    def subset_sizes(self, n_samples: int) -> dict[str, dict[str, int]]:
        """Count subjects, signals, and samples in each subset."""
        return {
            name: {
                "subjects": subjects.size,
                "signals": indices.size,
                "samples": indices.size * n_samples,
                "samples_per_signal": n_samples,
            }
            for name, indices, subjects in (
                ("train", self.train, self.train_subjects),
                ("validation", self.validation, self.validation_subjects),
                ("test", self.test, self.test_subjects),
            )
        }


def split_signals(
    subject_numbers: np.ndarray, train_fraction: float, val_fraction: float, seed: int
) -> SignalSplit:
    """Shuffle subjects into three nonempty subsets and keep each subject intact."""
    subjects = np.unique(subject_numbers)
    n_subjects = subjects.size
    if n_subjects < 3:
        raise ValueError("Subject-level splitting requires at least three subjects.")
    assigned_fraction = train_fraction + val_fraction
    if not (train_fraction >= 0 and val_fraction >= 0 and assigned_fraction <= 1):
        raise ValueError("Split fractions must be nonnegative and sum to at most one.")

    shuffled = np.random.default_rng(seed).permutation(subjects)
    train_end = min(max(1, int(train_fraction * n_subjects)), n_subjects - 2)
    validation_end = min(
        max(train_end + 1, int(assigned_fraction * n_subjects)),
        n_subjects - 1,
    )
    train, validation, test = np.split(shuffled, [train_end, validation_end])
    return SignalSplit(
        signal_subjects=subject_numbers,
        train=np.flatnonzero(np.isin(subject_numbers, train)),
        validation=np.flatnonzero(np.isin(subject_numbers, validation)),
        test=np.flatnonzero(np.isin(subject_numbers, test)),
        train_subjects=train,
        validation_subjects=validation,
        test_subjects=test,
    )


def save_split(split: SignalSplit, path: Path) -> None:
    """Save signal row indices, subject numbers and the subject of every row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        signal_subjects=split.signal_subjects,
        train=split.train,
        validation=split.validation,
        test=split.test,
        train_subjects=split.train_subjects,
        validation_subjects=split.validation_subjects,
        test_subjects=split.test_subjects,
    )


def load_split(path: Path) -> SignalSplit:
    """Load signal rows and subject numbers for each subset."""
    with np.load(path) as arrays:
        return SignalSplit(
            signal_subjects=arrays["signal_subjects"],
            train=arrays["train"],
            validation=arrays["validation"],
            test=arrays["test"],
            train_subjects=arrays["train_subjects"],
            validation_subjects=arrays["validation_subjects"],
            test_subjects=arrays["test_subjects"],
        )
