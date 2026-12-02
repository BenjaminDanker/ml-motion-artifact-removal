"""Load one version's prepared signals and subject split."""

import numpy as np

from methods.base import Version
from methods.sequence import SequenceVersion
from simulation.training_pairs import TrainingPairs, load_training_pairs
from training.background import BackgroundSignals, load_background
from training.splits import SignalSplit, load_split


def load_prepared_data(
    version: Version,
) -> tuple[TrainingPairs | BackgroundSignals, SignalSplit]:
    """Require both artifacts and verify the split refers to the saved rows."""
    data_path = version.training_data_file
    if isinstance(version, SequenceVersion):
        label, load_data = "Background signals", load_background
    else:
        label, load_data = "Training pairs", load_training_pairs
    prepare = f"`uv run main.py prepare {version.name}`"
    for path, description in (
        (data_path, label),
        (version.data_split_file, "Data split"),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{description} file is missing at {path}. Run {prepare} to create it."
            )

    data = load_data(data_path)
    split = load_split(version.data_split_file)
    if not np.array_equal(split.signal_subjects, data.subject_numbers):
        raise ValueError(
            f"The split at {version.data_split_file} no longer matches the rows in "
            f"{data_path}. Run {prepare} again."
        )
    return data, split
