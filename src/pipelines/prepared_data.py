"""Load one version's prepared signals and subject split."""

import numpy as np

from benchmark.settings import BENCHMARK_V2, BenchmarkConfig, BenchmarkV2Config
from datasets import ds007420, rest_movie_working_memory
from methods.base import Version
from methods.sequence import SequenceVersion
from simulation.training_pairs import TrainingPairs, load_training_pairs
from training.background import Background, RaggedBackground, load_background
from training.splits import (
    PreparedSplit, SignalSplit, load_split, split_rest_movie_working_memory,
)


def check_prepared_split(
    version: Version, split: PreparedSplit, benchmark: BenchmarkConfig
) -> None:
    """Protect benchmark subjects using each split's dataset identity."""
    paths = version.preparation.paths
    splits = {ds007420.NAME: split} if isinstance(split, SignalSplit) else split
    for name, subset in splits.items():
        root = paths.dataset_root(name)
        subjects = (*subset.train_subjects, *subset.validation_subjects)
        benchmark.check_split(root, subjects, name)
        if name != ds007420.NAME and not isinstance(benchmark, BenchmarkV2Config):
            BENCHMARK_V2.check_split(root, subjects, name)
        if name == rest_movie_working_memory.NAME:
            held_out = split_rest_movie_working_memory(root).test_subjects
            if overlap := sorted(set(held_out).intersection(subjects)):
                raise ValueError(
                    f"Found held-out {name} subjects in the split: {overlap}."
                )


def load_prepared_data(
    version: Version,
) -> tuple[TrainingPairs | Background, PreparedSplit]:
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
    if isinstance(data, RaggedBackground):
        matches = (
            isinstance(version, SequenceVersion)
            and version.uses_ragged_background
            and isinstance(split, dict)
            and tuple(split) == version.background_datasets
            and set(split) == set(data.datasets)
            and data.sampling_rate_hz == version.background_sampling_rate_hz
            and all(np.array_equal(
                subset.signal_subjects, data.subject_numbers[data.datasets == name]
            ) for name, subset in split.items())
        )
    else:
        matches = (
            (
                not isinstance(version, SequenceVersion)
                or not version.uses_ragged_background
            )
            and isinstance(split, SignalSplit)
            and np.array_equal(split.signal_subjects, data.subject_numbers)
        )
    if not matches:
        raise ValueError(
            f"The split at {version.data_split_file} no longer matches the rows in "
            f"{data_path}. Run {prepare} again."
        )
    return data, split
