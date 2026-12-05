from collections.abc import Callable
from dataclasses import replace
from os import utime
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np

from benchmark.inputs import input_id
from benchmark.settings import BENCHMARK_V7
from benchmark.simulated import (
    SensorCheckedSimulatedRun,
    load_simulated_benchmark,
    simulated_sensor_checks,
)
from config import PathsConfig
from datasets import ds006377, ds007420
from datasets.bids import events_path
from methods.base import Version
from preprocessing.dataset_loading import load_resting_state_runs


def test_v7_input_id_uses_relative_paths_and_file_contents(tmp_path: Path) -> None:
    first = tmp_path / "first/data/raw" / ds007420.NAME
    second = tmp_path / "second/data/raw" / ds007420.NAME
    names = ["sub-171/nirs/motion.snirf", "sub-171/nirs/motion_events.tsv"]
    (first / names[0]).parent.mkdir(parents=True)
    (first / names[0]).write_bytes(b"recording")
    (first / names[1]).write_bytes(b"onset\n12\n")
    copytree(first, second, copy_function=copyfile)
    utime(second / names[0], ns=(0, 0))
    assert (first / names[0]).stat().st_mtime_ns != 0
    assert (second / names[0]).stat().st_mtime_ns == 0

    original = replace(BENCHMARK_V7, paths=PathsConfig(raw_data_dir=first))
    copied = replace(BENCHMARK_V7, paths=PathsConfig(raw_data_dir=second))
    expected = input_id(original, (first / name for name in names))
    assert expected == "7859c007820a"
    paths = [second / name for name in names]
    assert input_id(copied, paths) == expected
    paths[1].write_bytes(b"onset\n13\n")
    assert input_id(copied, paths) != expected


def test_v7_simulates_only_sensor_checked_stretches(
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    add_gyro: Callable[..., None],
) -> None:
    paths = version_at("none_v1").preparation.paths
    config = replace(
        BENCHMARK_V7, paths=paths, subjects=(171,), sampling_rate_hz=8,
        simulation=replace(BENCHMARK_V7.simulation, hrf_free_fraction=1),
    )
    root = paths.dataset_root(ds006377.NAME)
    for subject in range(1, 4):
        (root / f"sub-{subject}/nirs").mkdir(parents=True)
    held_out, = config.test_subjects(ds006377.NAME, root)
    for run in (1, 2):
        original = write_run(
            paths.raw_data_dir / f"sub-171/nirs/task-Rest_run-{run}_nirs.snirf",
            duration=155, rest_duration=145,
        )
        name = f"sub-{held_out}_task-001RestingLH_run-{run}_nirs.snirf"
        added = write_run(
            root / f"sub-{held_out}/nirs" / name, duration=155, has_stim=False
        )
        events_path(added).write_text("onset\n2\n147\n")
        if run == 1:
            add_gyro(original, 75)
            add_gyro(added, 75)

    groups, cache = load_simulated_benchmark(config)
    cached, same_cache = load_simulated_benchmark(config)
    assert cache == same_cache and cache.parent.name == config.name
    assert isinstance(groups, list) and isinstance(cached, list)
    assert [name for name, _ in groups] == [ds007420.NAME] * 2 + [ds006377.NAME] * 2
    preprocessing = replace(config.background_preprocessing, target_sampling_rate_hz=8)
    for name, subject in ((ds007420.NAME, 171), (ds006377.NAME, held_out)):
        initial, sensorless = load_resting_state_runs(
            paths.dataset_root(name), preprocessing, dataset=name, subjects=(subject,),
            preserve_lengths=True, include_hbr=True,
        )
        stretches = [initial.time + 2.125 < 71, initial.time + 2.125 > 79]
        for data, saved, keep in zip(
            [data for group, data in groups if group == name],
            [data for group, data in cached if group == name],
            stretches, strict=True,
        ):
            assert isinstance(data, SensorCheckedSimulatedRun)
            assert data.time[0] == 0 and keep.sum() >= 60 * 8
            np.testing.assert_array_equal(data.clean_signals, initial.hbo[keep].T)
            np.testing.assert_array_equal(data.clean_hbr, initial.hbr[keep].T)
            np.testing.assert_array_equal(data.wavelengths, initial.wavelengths)
            for field, values in vars(data).items():
                np.testing.assert_array_equal(values, getattr(saved, field))
        assert simulated_sensor_checks(cache)[name] == {
            "removed_seconds": (
                initial.time.size + sensorless.time.size - sum(k.sum() for k in stretches)
            ) / 8,
            "removed_runs": 1,
            "sensorless_seconds": sensorless.time.size / 8,
            "sensorless_runs": 1,
            "retained_stretches": 2,
        }
    assert {data.run_numbers[0] for _, data in groups} == {1, 3}
    assert input_id(config, ()) != input_id(replace(config, min_clean_stretch_sec=61), ())
    assert input_id(config, ()) != input_id(
        replace(config, imu_motion=replace(config.imu_motion, dilation_sec=2)), ()
    )
