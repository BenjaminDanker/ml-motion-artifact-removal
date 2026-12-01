"""Load one version's prepared pairs and subject split."""

import numpy as np

from methods.base import Version
from simulation.training_pairs import TrainingPairs, load_training_pairs
from training.splits import SignalSplit, load_split


def load_prepared_data(version: Version) -> tuple[TrainingPairs, SignalSplit]:
    """Require both artifacts and verify the split refers to the saved rows."""
    prepare = f"`uv run main.py prepare {version.name}`"
    for path, description in (
        (version.training_pairs_file, "Training pairs"),
        (version.data_split_file, "Data split"),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{description} file is missing at {path}. Run {prepare} to create it."
            )

    pairs = load_training_pairs(version.training_pairs_file)
    split = load_split(version.data_split_file)
    if not np.array_equal(split.signal_subjects, pairs.subject_numbers):
        raise ValueError(
            f"The split at {version.data_split_file} no longer matches the rows in "
            f"{version.training_pairs_file}. Run {prepare} again."
        )
    return pairs, split
