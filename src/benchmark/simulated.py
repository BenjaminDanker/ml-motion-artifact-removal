"""Build and cache the common simulated benchmark signal rows."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from benchmark.inputs import input_id
from benchmark.settings import BenchmarkConfig
from preprocessing.dataset_loading import find_run_paths, load_resting_state_runs
from simulation.randomized import RandomizedSimulation, simulate_randomized


@dataclass(frozen=True)
class SimulatedBenchmark(RandomizedSimulation):
    time: np.ndarray
    subject_numbers: np.ndarray
    run_numbers: np.ndarray


def _build(config: BenchmarkConfig) -> SimulatedBenchmark:
    preprocessing = replace(
        config.background_preprocessing,
        target_sampling_rate_hz=config.sampling_rate_hz,
    )
    runs = load_resting_state_runs(
        config.paths.raw_data_dir, preprocessing, subjects=config.subjects
    )
    config.require_subjects((run.subject_number for run in runs), "usable rest data")
    background = np.vstack([run.hbo.T for run in runs])
    simulation = simulate_randomized(
        background,
        config.sampling_rate_hz,
        np.random.default_rng(config.random_seed),
        config.simulation,
    )
    return SimulatedBenchmark(
        **vars(simulation),
        time=runs[0].time,
        subject_numbers=np.repeat(
            [run.subject_number for run in runs], [run.hbo.shape[1] for run in runs]
        ),
        run_numbers=np.repeat(
            [run.run_number for run in runs], [run.hbo.shape[1] for run in runs]
        ),
    )


def load_simulated_benchmark(
    config: BenchmarkConfig,
) -> tuple[SimulatedBenchmark, Path]:
    """Reuse arrays until the selected recordings or settings change."""
    raw_data_dir = config.paths.raw_data_dir
    runs = find_run_paths(
        raw_data_dir, config.background_preprocessing.run_file_pattern,
        config.subjects,
    )
    config.require_subjects((subject for subject, _, _ in runs), "rest recordings")
    key = input_id(config, (path for _, _, path in runs))
    cache_file = config.paths.processed_root / config.name / f"simulated-{key}.npz"
    if cache_file.is_file():
        with np.load(cache_file) as arrays:
            return SimulatedBenchmark(**arrays), cache_file

    data = _build(config)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_file.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, **vars(data))
            temporary.close()
            temporary_path.replace(cache_file)
        finally:
            temporary_path.unlink(missing_ok=True)
    return data, cache_file
