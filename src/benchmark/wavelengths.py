"""Recover recording wavelengths for methods that work in optical density."""

from pathlib import Path

import numpy as np
from cedalion import io

from benchmark.settings import BenchmarkV3Config
from datasets import ds005929, ds006377, ds007420
from preprocessing.dataset_loading import rest_run_paths


def resting_sources(
    config: BenchmarkV3Config,
) -> dict[tuple[str, int, int], Path]:
    """Index the source of each cached simulated run by its existing identifiers."""
    sources = {}
    for dataset, root in (
        (ds007420.NAME, config.paths.raw_data_dir),
        (ds006377.NAME, config.paths.dataset_root(ds006377.NAME)),
    ):
        subjects = config.test_subjects(dataset, root)
        for subject, run, path in rest_run_paths(
            dataset, root, config.background_preprocessing, subjects
        ):
            sources[dataset, subject, run] = path
    return sources


def recording_wavelengths(dataset: str, path: Path) -> np.ndarray:
    """Read the same amplitude wavelengths used by the preprocessing reader."""
    if dataset == ds006377.NAME:
        recording = ds006377.read_recording(path)
    elif dataset == ds005929.NAME:
        recording = ds005929.read_recording(path)
    else:
        recording = io.read_snirf(path)[0]
    return recording["amp"].wavelength.to_numpy()
