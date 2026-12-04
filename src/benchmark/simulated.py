"""Build and cache the common simulated benchmark signal rows."""

import json
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from benchmark.inputs import grouped_input_id, input_id
from benchmark.settings import (
    BenchmarkConfig, BenchmarkV2Config, BenchmarkV3Config, BenchmarkV7Config,
)
from datasets import ds006377, ds007420
from preprocessing.dataset_loading import (
    RestingRun,
    load_resting_state_runs,
    rest_input_paths,
    rest_run_paths,
)
from simulation.randomized import RandomizedSimulation, simulate_randomized
from simulation.run import simulate_run
from training.imu_background import clean_background


@dataclass(frozen=True)
class SimulatedBenchmark(RandomizedSimulation):
    time: np.ndarray
    subject_numbers: np.ndarray
    run_numbers: np.ndarray


@dataclass(frozen=True)
class SimulatedRunBenchmark(SimulatedBenchmark):
    channel_labels: np.ndarray
    clean_hbr: np.ndarray
    noisy_hbr: np.ndarray
    hbr_hrf_regressors: np.ndarray
    hbr_hrf_amplitudes: np.ndarray


@dataclass(frozen=True)
class SensorCheckedSimulatedRun(SimulatedRunBenchmark):
    wavelengths: np.ndarray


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


def _simulate_run(
    run: RestingRun, config: BenchmarkV3Config, rng: np.random.Generator,
) -> SimulatedRunBenchmark:
    if run.hbr is None or run.channel_labels is None or run.wavelengths is None:
        raise ValueError("Benchmark v3 requires both chromophores and channel metadata.")
    first, second = run.wavelengths
    result = simulate_run(
        run.hbo.T, config.sampling_rate_hz, rng, config.simulation,
        background_hbr=run.hbr.T, wavelengths=(float(first), float(second)),
    )
    hbr = result.hbr
    assert hbr is not None
    channels = run.channel_labels.size
    values = dict(
        **vars(result.hbo),
        time=run.time,
        subject_numbers=np.full(channels, run.subject_number),
        run_numbers=np.full(channels, run.run_number),
        channel_labels=run.channel_labels,
        clean_hbr=hbr.clean_signals,
        noisy_hbr=hbr.noisy_signals,
        hbr_hrf_regressors=hbr.hrf_regressors,
        hbr_hrf_amplitudes=hbr.hrf_amplitudes,
    )
    if isinstance(config, BenchmarkV7Config):
        return SensorCheckedSimulatedRun(**values, wavelengths=run.wavelengths)
    return SimulatedRunBenchmark(**values)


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
    paths = {
        name: rest_run_paths(name, root, preprocessing, subjects[name])
        for name, root in roots.items()
    }
    inputs = {
        name: rest_input_paths(name, runs) for name, runs in paths.items()
    }
    key = grouped_input_id(config, inputs)
    cache_file = config.paths.processed_root / config.name / f"simulated-{key}.npz"
    both = isinstance(config, BenchmarkV3Config)
    data_type = SimulatedRunBenchmark if both else SimulatedBenchmark
    sensor_checked = isinstance(config, BenchmarkV7Config)
    if sensor_checked:
        data_type = SensorCheckedSimulatedRun
    if cache_file.is_file():
        with np.load(cache_file) as arrays:
            return [
                (name, data_type(**{
                    key: arrays[f"run_{index}_{key}"]
                    for key in data_type.__dataclass_fields__
                }))
                for index, name in enumerate(arrays["datasets"].tolist())
            ], cache_file

    rng = np.random.default_rng(config.random_seed)
    groups: SimulatedGroups = []
    sensor_checks = {}
    for name, root in roots.items():
        runs = load_resting_state_runs(
            root, preprocessing, subjects=subjects[name], dataset=name,
            preserve_lengths=True, include_hbr=both,
        )
        missing = sorted(set(subjects[name]) - {run.subject_number for run in runs})
        if missing:
            raise ValueError(
                f"{config.name} is missing usable {name} rest data for {missing}."
            )
        if isinstance(config, BenchmarkV7Config):
            rate = config.sampling_rate_hz
            cleaned = clean_background(
                runs, paths[name], name, ceil(config.min_clean_stretch_sec * rate),
                require_sensor=True, imu_motion=config.imu_motion,
            )
            runs = cleaned.runs
            if not runs:
                raise ValueError(
                    f"{config.name} has no sensor-checked {name} rest stretches "
                    f"of at least {config.min_clean_stretch_sec:g} s."
                )
            sensor_checks[name] = {
                "removed_seconds": cleaned.removed_samples / rate,
                "removed_runs": cleaned.removed_runs,
                "sensorless_seconds": cleaned.sensorless_samples / rate,
                "sensorless_runs": cleaned.sensorless_runs,
                "retained_stretches": len(runs),
            }
        if isinstance(config, BenchmarkV3Config):
            groups.extend((name, _simulate_run(run, config, rng)) for run in runs)
        else:
            groups.extend((name, _simulate_runs([run], config, rng)) for run in runs)
    arrays = simulation_group_arrays(groups)
    if sensor_checked:
        arrays["sensor_checks"] = np.array(json.dumps(sensor_checks))
    save_simulation_arrays(cache_file, arrays)
    return groups, cache_file


def simulated_sensor_checks(cache_file: Path) -> dict[str, dict[str, int | float]]:
    """Read the sensor-check counts recorded with the simulated inputs."""
    with np.load(cache_file) as arrays:
        return json.loads(arrays["sensor_checks"].item())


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
