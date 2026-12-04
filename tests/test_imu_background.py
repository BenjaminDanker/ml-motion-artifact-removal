import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from datasets import ds007420, rest_movie_working_memory as dataset
from datasets.imu import IMUMotionConfig, gyroscopes, motion_mask
from methods.base import Version
from methods.sequence import SequenceVersion
from pipelines import prepare_training_data
from pipelines.prepared_data import load_prepared_data
from training.background import RaggedBackground
from training.splits import split_rest_movie_working_memory, split_signals


def test_gyros_use_axis_timestamps_and_mark_motion_from_either_sensor() -> None:
    time = np.arange(0, 15, 0.5)

    def trace(times: list[float], values: list[float]) -> xr.DataArray:
        return xr.DataArray(values, coords={"time": times}, dims="time")

    flat = trace([0, 14.5], [9, 9])
    aux = {
        "gyroscope_1_x": trace(
            [0, 3.5, 2.5, 3, 4.5, 5, 5.5, 14.5], [50, 50, 50, 55, 50, 56, 50, 50]
        ),
        "gyroscope_1_y": flat,
        "gyroscope_1_z": flat,
        "GYRO_X_4": flat,
        "GYRO_Y_4": trace([0, 9.25, 9.75, 14.5], [9, 9, 21, 9]),
        "GYRO_Z_4": flat,
        "GYRO_X_5": trace([0, 0], [0, 100]),
        "GYRO_Y_5": flat,
        "GYRO_Z_5": flat,
        "gyroscope_2_x": trace([0, 14.5], [0, 1000]),
        "accelerometer_1_z": flat,
    }
    sensors = gyroscopes(aux, time)
    assert len(sensors) == 2
    assert sensors[1][19, 1] == 15
    assert sensors[0][6, 0] == 55
    base = motion_mask(sensors, time, IMUMotionConfig(dilation_sec=0))
    np.testing.assert_array_equal(time[base], [5, 9.5, 10, 10.5, 11, 11.5, 12, 12.5])
    np.testing.assert_array_equal(
        motion_mask(sensors, time),
        ((time >= 4) & (time <= 6)) | ((time >= 8.5) & (time <= 13.5)),
    )
    aux["gyroscope_1_x"] = trace([0, 14.5], [0, np.nan])
    with pytest.raises(ValueError, match="Invalid gyroscope trace"):
        gyroscopes(aux, time)
    valid, = gyroscopes(aux, time, skip_invalid=True)
    np.testing.assert_array_equal(valid, sensors[1])


def test_prepare_keeps_separate_quiet_crops_and_excludes_test_subjects(
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    add_gyro: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    version = version_at("mcunet_v4")
    assert isinstance(version, SequenceVersion) and version.training is not None
    version = replace(
        version, background_datasets=(dataset.NAME,), background_sampling_rate_hz=8,
        training=replace(version.training, crop_length=64),
    )
    root = version.preparation.paths.dataset_root(dataset.NAME)
    for subject in range(1, 17):
        (root / f"sub-{subject}/nirs").mkdir(parents=True)
    expected = split_rest_movie_working_memory(root)
    assert len(expected.test_subjects) == 4
    assert len(expected.train_subjects) + len(expected.validation_subjects) == 12
    # Invalid held-out files fail immediately if preparation attempts to read them.
    for subject in expected.test_subjects:
        (root / f"sub-{subject}/nirs/sub-{subject}_task-RS_run-1_nirs.snirf").touch()
    for subject in (*expected.train_subjects, *expected.validation_subjects):
        path = write_run(
            root / f"sub-{subject}/nirs/sub-{subject}_task-RS_run-2_nirs.snirf",
            duration=50, rest_duration=40,
        )
        add_gyro(path, 7, 25)
    subject = int(expected.train_subjects[0])
    write_run(
        root / f"sub-{subject}/nirs/sub-{subject}_task-RS_run-1_nirs.snirf",
        has_stim=False,
    )

    plain = replace(version, name="mcunet_v4_plain", imu_clean_background=False)
    with pytest.warns(UserWarning, match="Missing Rest stimulus"):
        prepare_training_data.main(plain)
    uncleaned, _ = load_prepared_data(plain)
    assert isinstance(uncleaned, RaggedBackground)
    np.testing.assert_array_equal(np.unique(np.diff(uncleaned.offsets)), [319])
    assert set(uncleaned.run_numbers) == {2}

    prepare_training_data.main(version)
    cleaned, splits = load_prepared_data(version)
    assert isinstance(cleaned, RaggedBackground)
    split = splits[dataset.NAME]
    assert set(split.test_subjects) == set(expected.test_subjects)
    assert not set(cleaned.subject_numbers) & set(expected.test_subjects)
    assert split.test.size == 0
    assert set(split.train_subjects) == set(expected.train_subjects)
    assert min(np.diff(cleaned.offsets)) >= 64
    subject = int(split.train_subjects[0])
    hbo, hbr, *_ = uncleaned.crop_run(dataset.NAME, subject, 2, 0, 319)
    for segment, interval in enumerate((slice(72, 151), slice(216, 319)), start=2):
        crop = cleaned.crop_run(
            dataset.NAME, subject, segment, 0, interval.stop - interval.start
        )
        np.testing.assert_array_equal(crop[0], hbo[:, interval])
        np.testing.assert_array_equal(crop[1], hbr[:, interval])
    report = json.loads((version.results_dir / "preparation.json").read_text())
    summary = report["datasets"][dataset.NAME]
    assert summary["source"] == "cache"
    assert summary["retained_stretches"] == 24
    assert summary["imu_removed_seconds"] == 12 * (319 - 79 - 103) / 8
    assert f"{dataset.NAME}: removed" in capsys.readouterr().out


def test_prepare_requires_a_gyroscope_only_when_both_options_are_on(
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    add_gyro: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    version = version_at("mcunet_v6")
    assert isinstance(version, SequenceVersion) and version.training is not None
    version = replace(
        version, background_datasets=(ds007420.NAME,), background_sampling_rate_hz=8,
        training=replace(version.training, crop_length=64),
    )
    root = version.preparation.paths.raw_data_dir
    split_config = version.preparation.split
    subjects = np.arange(1, 6)
    split = split_signals(
        subjects, split_config.train_fraction, split_config.val_fraction,
        split_config.random_seed,
    )
    lost, partial, *_ = split.train_subjects
    for subject in subjects:
        path = write_run(root / f"sub-{subject}/nirs/task-Rest_run-1_nirs.snirf")
        if subject != lost:
            add_gyro(path)
    write_run(root / f"sub-{partial}/nirs/task-Rest_run-2_nirs.snirf")

    optional = replace(version, name="mcunet_v6_optional", imu_require_sensor=False)
    disabled = replace(version, name="mcunet_v6_disabled", imu_clean_background=False)
    for variant in (optional, disabled, version):
        prepare_training_data.main(variant)
        background, splits = load_prepared_data(variant)
        assert isinstance(background, RaggedBackground) and isinstance(splits, dict)
        report = json.loads((variant.results_dir / "preparation.json").read_text())
        summary = report["datasets"][ds007420.NAME]
        training = splits[ds007420.NAME].train_subjects
        if variant == version:
            assert set(training) == set(split.train_subjects) - {lost}
            assert set(background.subject_numbers) == set(subjects) - {lost}
            assert set(background.run_numbers) == {1}
            assert summary["imu_sensorless_runs"] == 2
            assert summary["imu_sensorless_seconds"] == 2 * 223 / 8
        else:
            np.testing.assert_array_equal(training, split.train_subjects)
            assert set(background.subject_numbers) == set(subjects)
            assert set(background.run_numbers) == {1, 2}
            assert "imu_sensorless_runs" not in summary
    output = capsys.readouterr().out
    assert "dropped 2 runs (55.75 s) with no usable gyroscope" in output
