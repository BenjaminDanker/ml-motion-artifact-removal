from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmark.motion import MotionRun, load_motion_recording
from benchmark.settings import BENCHMARK_V2
from config import PreprocessingConfig
from datasets import ds005929, ds006377, ds007420
from datasets.bids import events_path
from preprocessing.dataset_loading import load_resting_state_runs


def test_ds007420_discovers_rest_and_motion_by_numeric_subject(tmp_path: Path) -> None:
    for subject, task in ((20, "Resting"), (3, "Rest"), (3, "Motion"), (3, "Other")):
        path = tmp_path / f"sub-{subject}/nirs/task-{task}_nirs.snirf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    nested = tmp_path / "sub-20/ses-03/nirs/sub-20_ses-03_task-Motion_nirs.snirf"
    nested.parent.mkdir(parents=True)
    nested.touch()
    assert ds007420.motion_runs(tmp_path, [20]) == [(20, 1, nested)]
    assert [(subject, run) for subject, run, _ in ds007420.rest_runs(tmp_path)] == [
        (3, 1), (20, 1),
    ]
    assert [path.name for _, _, path in ds007420.motion_runs(tmp_path, [3])] == [
        "task-Motion_nirs.snirf",
    ]


def test_ds006377_crops_between_markers_and_counts_skipped_runs(
    tmp_path: Path, write_run: Callable[..., Path]
) -> None:
    folder = tmp_path / "sub-17/nirs"
    rest = write_run(folder / "sub-17_task-001RestingLH_run-1_nirs.snirf")
    events_path(rest).write_text("onset\tduration\n26\t10\n4\t10\n")
    single = folder / "sub-17_task-002RestingRH_run-1_nirs.snirf"
    single.touch()
    events_path(single).write_text("onset\n4\n")
    (folder / "sub-17_task-004BallSqueezingRH_run-1_nirs.snirf").touch()

    assert ds006377.rest_block(rest) == (4, 26)
    with pytest.warns(UserWarning, match="skipped 1 of 2 resting runs"):
        runs = load_resting_state_runs(
            tmp_path, PreprocessingConfig(), dataset=ds006377.NAME
        )
    assert len(runs) == 1
    assert runs[0].hbo.shape == (175, 2)
    assert runs[0].time[-1] == 174 / 8


def test_ds005929_repairs_probe_and_builds_duration_based_windows(
    tmp_path: Path, write_run: Callable[..., Path]
) -> None:
    path = write_run(
        tmp_path / "sub-6016/ses-1/nirs/sub-6016_ses-1_task-MA_run-01_nirs.snirf",
        has_stim=False, sampling_rate=50, duration=50,
    )
    with h5py.File(path, "r+") as file:
        probe = file["nirs/probe"]
        for key in list(probe):
            if "Pos" in key:
                probe[key][...] = probe[key][...] / 10
        for dim in (2, 3):
            probe.create_dataset(f"landmarkPos{dim}D", shape=(0, 0))
        file["nirs/metaDataTags/TimeUnit"][...] = "unknown"
    events = events_path(path)
    events.write_text("onset\tduration\ttrial_type\n10\t10\tNod\n30\t4\tSpeak\n")
    before = path.read_bytes()
    assert ds005929.motion_runs(tmp_path) == [(6016, 1, path)]

    recording = ds005929.read_recording(path)
    for geometry in (recording.geo2d, recording.geo3d):
        distance = geometry.sel(label="D1") - geometry.sel(label="S1")
        assert np.linalg.norm(distance.pint.to("mm").pint.dequantify()) == 30
    assert recording.meta_data["TimeUnit"] == "s"

    config = replace(BENCHMARK_V2, sampling_rate_hz=8)
    motion = load_motion_recording(
        MotionRun(6016, 1, path, events, ds005929.NAME),
        config, config.motion_reference_preprocessing,
    )
    t = motion.time
    np.testing.assert_array_equal(
        motion.movement, ((t >= 9) & (t <= 20)) | ((t >= 29) & (t <= 34))
    )
    np.testing.assert_array_equal(motion.quiet, (t < 6) | ((t > 23) & (t < 26)) | (t > 37))
    assert motion.reference.shape == (2, 400)
    assert path.read_bytes() == before
