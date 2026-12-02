"""Build and cache the common simulated benchmark signal rows."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from benchmark.inputs import grouped_input_id, input_id
from benchmark.settings import BenchmarkConfig, BenchmarkV2Config
from datasets import ds006377, ds007420
from preprocessing.dataset_loading import (
    RestingRun,
    load_resting_state_runs,
    rest_input_paths,
    rest_run_paths,
)
from simulation.randomized import RandomizedSimulation, simulate_randomized


@dataclass(frozen=True)
class SimulatedBenchmark(RandomizedSimulation):
    time: np.ndarray
    subject_numbers: np.ndarray
    run_numbers: np.ndarray


SimulatedGroups = list[tuple[str, SimulatedBenchmark]]


def _build(config: BenchmarkConfig) -> SimulatedBenchmark:
    preprocessing = replace(
        config.background_preprocessing,
        target_sampling_rate_hz=config.sampling_rate_hz,
    )
    runs = load_resting_state_runs(
        config.paths.raw_data_dir, preprocessing, subjects=config.subjects
    )
    config.require_subjects((run.subject_number for run in runs), "usable rest data")
    return _simulate_runs(runs, config, np.random.default_rng(config.random_seed))


def _simulate_runs(
    runs: list[RestingRun], config: BenchmarkConfig, rng: np.random.Generator
) -> SimulatedBenchmark:
    background = np.vstack([run.hbo.T for run in runs])
    simulation = simulate_randomized(
        background,
        config.sampling_rate_hz,
        rng,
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
) -> tuple[SimulatedBenchmark | SimulatedGroups, Path]:
    """Reuse arrays until the selected recordings or settings change."""
    if isinstance(config, BenchmarkV2Config):
        return _load_simulated_groups(config)

    raw_data_dir = config.paths.raw_data_dir
    runs = ds007420.rest_runs(
        raw_data_dir, config.subjects, config.background_preprocessing.run_file_pattern,
    )
    config.require_subjects((subject for subject, _, _ in runs), "rest recordings")
    key = input_id(config, (path for _, _, path in runs))
    cache_file = config.paths.processed_root / config.name / f"simulated-{key}.npz"
    if cache_file.is_file():
        with np.load(cache_file) as arrays:
            return SimulatedBenchmark(**arrays), cache_file

    data = _build(config)
    save_simulation_arrays(cache_file, vars(data))
    return data, cache_file


def simulation_group_arrays(groups: SimulatedGroups) -> dict[str, np.ndarray]:
    """Flatten run groups into named arrays for NPZ storage."""
    arrays = {"datasets": np.array([name for name, _ in groups])}
    for index, (_, data) in enumerate(groups):
        arrays.update({
            f"run_{index}_{key}": value for key, value in vars(data).items()
        })
    return arrays


def _load_simulated_groups(config: BenchmarkV2Config) -> tuple[SimulatedGroups, Path]:
    """Reuse or build simulated inputs on independent per-run grids."""
    preprocessing = replace(
        config.background_preprocessing,
        target_sampling_rate_hz=config.sampling_rate_hz,
    )
    datasets = (ds007420.NAME, ds006377.NAME)
    roots = {name: config.paths.dataset_root(name) for name in datasets}
    subjects = {name: config.test_subjects(name, root) for name, root in roots.items()}
    inputs = {
        name: rest_input_paths(
            name, rest_run_paths(name, root, preprocessing, subjects[name])
        )
        for name, root in roots.items()
    }
    key = grouped_input_id(config, inputs)
    cache_file = config.paths.processed_root / config.name / f"simulated-{key}.npz"
    if cache_file.is_file():
        with np.load(cache_file) as arrays:
            return [
                (name, SimulatedBenchmark(**{
                    key: arrays[f"run_{index}_{key}"]
                    for key in SimulatedBenchmark.__dataclass_fields__
                }))
                for index, name in enumerate(arrays["datasets"].tolist())
            ], cache_file

    rng = np.random.default_rng(config.random_seed)
    groups: SimulatedGroups = []
    for name, root in roots.items():
        runs = load_resting_state_runs(
            root, preprocessing, subjects=subjects[name], dataset=name,
            preserve_lengths=True,
        )
        missing = sorted(set(subjects[name]) - {run.subject_number for run in runs})
        if missing:
            raise ValueError(
                f"{config.name} is missing usable {name} rest data for {missing}."
            )
        groups.extend((name, _simulate_runs([run], config, rng)) for run in runs)
    save_simulation_arrays(cache_file, simulation_group_arrays(groups))
    return groups, cache_file


def save_simulation_arrays(cache_file: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a compressed simulation cache atomically."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_file.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.close()
            temporary_path.replace(cache_file)
        finally:
            temporary_path.unlink(missing_ok=True)
