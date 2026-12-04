"""Split signal rows by subject and save their assignments."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config import SubjectSplitConfig
from datasets import ds006377, rest_movie_working_memory
from datasets.bids import subject_numbers as bids_subject_numbers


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
    subject_numbers: np.ndarray, train_fraction: float, val_fraction: float,
    seed: int, *, subjects: np.ndarray | None = None,
) -> SignalSplit:
    """Shuffle subjects into three nonempty subsets and keep each subject intact."""
    subjects = np.unique(subject_numbers if subjects is None else subjects)
    if not np.isin(subject_numbers, subjects).all():
        raise ValueError("Every signal subject must be included in the split.")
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


def split_ds006377(
    root: Path, row_subjects: np.ndarray | None = None
) -> SignalSplit:
    """Assign all discovered subjects before resting-run quality checks."""
    subjects = np.array(bids_subject_numbers(root), dtype=int)
    if subjects.size < 3:
        raise ValueError(f"{ds006377.NAME} requires at least three subjects in {root}.")
    config = SubjectSplitConfig(random_seed=ds006377.SPLIT_SEED)
    return split_signals(
        subjects if row_subjects is None else row_subjects,
        config.train_fraction, config.val_fraction, config.random_seed,
        subjects=subjects,
    )


def split_rest_movie_working_memory(
    root: Path, row_subjects: np.ndarray | None = None,
) -> SignalSplit:
    """Hold out four of 16 subjects, reserving one for validation."""
    subjects = np.array(bids_subject_numbers(root), dtype=int)
    if subjects.size != 16:
        raise ValueError(
            f"Expected 16 {rest_movie_working_memory.NAME} subjects in {root}."
        )
    return split_signals(
        subjects if row_subjects is None else row_subjects,
        11 / 16, 1 / 16, rest_movie_working_memory.SPLIT_SEED, subjects=subjects,
    )


DatasetSplits = dict[str, SignalSplit]
PreparedSplit = SignalSplit | DatasetSplits


def save_split(split: PreparedSplit, path: Path) -> None:
    """Save signal row indices, subject numbers and the subject of every row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(split, SignalSplit):
        arrays = vars(split)
    else:
        arrays = {
            f"{name}_{key}": values
            for name, subset in split.items()
            for key, values in vars(subset).items()
        }
        arrays["datasets"] = list(split)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        np.savez(temporary_path, **arrays)
        temporary_path.replace(path)


def load_split(path: Path) -> PreparedSplit:
    """Load signal rows and subject numbers for each subset."""
    with np.load(path) as arrays:
        if "datasets" in arrays:
            return {
                name: SignalSplit(**{
                    key: arrays[f"{name}_{key}"]
                    for key in SignalSplit.__dataclass_fields__
                })
                for name in arrays["datasets"].tolist()
            }
        return SignalSplit(**arrays)
