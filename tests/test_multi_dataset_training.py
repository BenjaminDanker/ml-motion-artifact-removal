import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2
from datasets import ds006377, ds007420
from datasets.bids import events_path
from methods.sequence import SequenceVersion
from pipelines import (
    evaluate_denoiser,
    prepare_background,
    prepare_training_data,
    train_denoiser,
)
from pipelines.prepared_data import load_prepared_data
from preprocessing.hbo_cache import load_hbo_cache
from simulation.artifact_bank import ArtifactBank
from simulation.randomized import RandomizedSimulation, RandomizedSimulationConfig
from training.background import RaggedBackground
from training.crops import BalancedCropSampler
from training.splits import SignalSplit, split_ds006377, split_signals


def test_balanced_crops_follow_dataset_weights_and_normalize_subject_counts() -> None:
    subjects = np.array([1, *([2] * 20), 3, 4])
    row_subjects = np.tile(subjects, 2)
    splits = {
        name: split_signals(subjects, 0.5, 0.25, 5)
        for name in (ds007420.NAME, ds006377.NAME)
    }
    assert set(splits[ds007420.NAME].train_subjects) == {2, 4}
    lengths = 5 + np.arange(row_subjects.size) % 7
    rows = [index * 100 + np.arange(length) for index, length in enumerate(lengths)]
    background = RaggedBackground(
        np.concatenate(rows), np.r_[0, np.cumsum(lengths)], row_subjects,
        np.repeat(list(splits), subjects.size), 8,
    )
    rng = np.random.default_rng(19)
    train = BalancedCropSampler(background, splits, "train", 4, (3, 1))
    crops = train.sample(12000, rng)
    drawn = crops[:, 0] // 100
    in_first = drawn < subjects.size
    assert in_first.mean() == pytest.approx(0.75, abs=0.015)
    for selected in (in_first, ~in_first):
        sampled_subjects = row_subjects[drawn[selected]]
        assert set(sampled_subjects) == {2, 4}
        assert (sampled_subjects == 2).mean() == pytest.approx(0.5, abs=0.025)
        row_counts = np.bincount(
            drawn[selected] % subjects.size, minlength=subjects.size
        )
        np.testing.assert_allclose(
            row_counts[1:21] / row_counts[1:21].sum(), 1 / 20, atol=0.02
        )
    np.testing.assert_array_equal(crops[:, -1] - crops[:, 0], 3)
    assert np.all(crops[:, 0] % 100 <= lengths[drawn] - 4)

    validation = BalancedCropSampler(background, splits, "validation", 4)
    val_rows = validation.sample(1000, rng)[:, 0] // 100
    assert (val_rows < subjects.size).mean() == pytest.approx(0.5, abs=0.05)
    assert set(row_subjects[val_rows]) == set(splits[ds007420.NAME].validation_subjects)


@pytest.fixture
def sequence_inputs(
    version_at: Callable[[str], SequenceVersion],
    write_run: Callable[..., Path],
) -> SequenceVersion:
    version = version_at("lstm_v3")
    paths = version.preparation.paths
    for subject in (1, 2, 3, 4, 5):
        write_run(paths.raw_data_dir / f"sub-{subject}/nirs/task-Rest_nirs.snirf")
        folder = paths.dataset_root(ds006377.NAME) / f"sub-{subject}/nirs"
        file = write_run(
            folder / f"sub-{subject}_task-001RestingLH_run-1_nirs.snirf",
            sampling_rate=10, has_stim=False,
        )
        events_path(file).write_text(f"onset\n3\n{24 + subject}\n")
    return replace(
        version, background_sampling_rate_hz=8, hidden_size=4,
        training=replace(
            version.training, crop_length=32, batch_size=2, num_steps=1,
            validation_batches=1, device="cpu",
        ),
    )


def test_prepare_resamples_ragged_rows_and_shares_cache(
    sequence_inputs: SequenceVersion, version_at: Callable[[str], SequenceVersion],
) -> None:
    import torch

    version = sequence_inputs
    paths = version.preparation.paths
    original_split = split_signals(np.arange(1, 6), 0.8, 0.1, 42)
    benchmark = replace(
        BENCHMARK_V2, paths=paths, subjects=tuple(original_split.test_subjects)
    )
    prepare_training_data.main(version, benchmark)
    background, split = load_prepared_data(version)
    assert isinstance(background, RaggedBackground)
    assert background.sampling_rate_hz == 8
    assert np.unique(np.diff(background.offsets)).size > 2
    assert set(split) == {ds007420.NAME, ds006377.NAME}

    preparation = json.loads((version.results_dir / "preparation.json").read_text())
    for name, summary in preparation["datasets"].items():
        runs = load_hbo_cache(Path(summary["hbo_cache_file"]))
        for run in runs:
            np.testing.assert_array_equal(run.time, np.arange(run.time.size) / 8)
        indices = np.flatnonzero(background.datasets == name)
        for index, expected in zip(indices, (row for run in runs for row in run.hbo.T)):
            start, stop = background.offsets[index:index + 2]
            np.testing.assert_array_equal(background.signals[start:stop], expected)

    expected = split_ds006377(paths.dataset_root(ds006377.NAME))
    np.testing.assert_array_equal(
        split[ds006377.NAME].test_subjects, expected.test_subjects
    )
    np.testing.assert_array_equal(
        split[ds007420.NAME].train_subjects, original_split.train_subjects
    )
    other = replace(version_at("unet_v2"), background_sampling_rate_hz=8)
    prepare_training_data.main(other, benchmark)
    cached = json.loads((other.results_dir / "preparation.json").read_text())
    for name in split:
        assert cached["datasets"][name]["source"] == "cache"
        assert cached["datasets"][name]["hbo_cache_file"] == (
            preparation["datasets"][name]["hbo_cache_file"]
        )

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_denoiser.main(version, benchmark)
    finally:
        torch.set_num_threads(threads)
    checkpoint = torch.load(version.checkpoint_file, weights_only=True)
    assert checkpoint["train_subjects_by_dataset"] == {
        name: sorted(subset.train_subjects.tolist()) for name, subset in split.items()
    }
    assert version.load(version.evaluation).train_subjects_by_dataset == {
        name: tuple(sorted(subset.train_subjects.tolist()))
        for name, subset in split.items()
    }


def test_prepare_rejects_leaked_ds006377_benchmark_subject(
    sequence_inputs: SequenceVersion, monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = sequence_inputs
    paths = version.preparation.paths

    def leaked(root: Path, rows: np.ndarray) -> SignalSplit:
        split = split_ds006377(root, rows)
        return replace(split, train_subjects=split.test_subjects)

    monkeypatch.setattr(prepare_background, "split_ds006377", leaked)
    benchmark = replace(BENCHMARK_V2, paths=paths, subjects=(1,))
    with pytest.raises(ValueError, match="benchmark_v2 test subjects .*ds006377"):
        prepare_training_data.main(version, benchmark)
    assert not version.training_data_file.exists()
    assert not version.data_split_file.exists()


def test_real_artifact_prepare_train_evaluate_uses_disjoint_cached_banks(
    sequence_inputs: SequenceVersion,
    version_at: Callable[[str], SequenceVersion],
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from training import sequence

    version = replace(
        sequence_inputs, name="lstm_v4_real-artifacts",
        artifact_bank=version_at("lstm_v4").artifact_bank,
        training=replace(
            sequence_inputs.training, num_steps=2, validation_interval=1,
            crop_length=128, batch_size=8,
        ),
    )
    paths = version.preparation.paths
    split = split_signals(np.arange(1, 6), 0.8, 0.1, 42)
    for subject in split.signal_subjects:
        motion = write_run(
            paths.raw_data_dir / f"sub-{subject}/nirs/task-Motion_nirs.snirf",
            has_stim=False,
        )
        events_path(motion).write_text("onset\n12\n")
        with h5py.File(motion, "r+") as file:
            data = file["nirs/data1"]
            values = data["dataTimeSeries"][...]
            active = (data["time"][...] >= 12) & (data["time"][...] < 15)
            values[active, 0] *= 1.15
            values[active, 1] *= 1.12
            data["dataTimeSeries"][...] = values
    benchmark = replace(
        BENCHMARK_V1, paths=paths,
        subjects=tuple(map(int, split.test_subjects)), sampling_rate_hz=8,
    )
    prepare_training_data.main(version, benchmark)
    preparation = json.loads((version.results_dir / "preparation.json").read_text())
    reports = preparation["artifact_banks"]
    expected = {
        "train": sorted(split.train_subjects.tolist()),
        "validation": sorted(split.validation_subjects.tolist()),
    }
    assert reports["train"]["cache_file"] != reports["validation"]["cache_file"]
    for name, report in reports.items():
        assert Path(report["cache_file"]).is_file()
        assert set(map(int, report["per_subject"])) == set(expected[name])
        assert report["events"] == report["events_kept"] == len(expected[name])
        assert report["segments_kept"] >= report["events_kept"]

    other = replace(version_at("unet_v3"), background_sampling_rate_hz=8)
    prepare_training_data.main(other, benchmark)
    other_report = json.loads((other.results_dir / "preparation.json").read_text())
    assert other_report["artifact_banks"] == reports

    calls = []
    simulate = sequence.simulate_with_artifact_bank

    def track(
        background: np.ndarray, rate: float, rng: np.random.Generator,
        config: RandomizedSimulationConfig, *,
        bank: ArtifactBank, fraction: float,
    ) -> RandomizedSimulation:
        calls.append((bank.subjects, rng, fraction))
        return simulate(background, rate, rng, config, bank=bank, fraction=fraction)

    monkeypatch.setattr(sequence, "simulate_with_artifact_bank", track)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_denoiser.main(version, benchmark)
        evaluate_denoiser.main(version, benchmark)
    finally:
        torch.set_num_threads(threads)
    checkpoint = torch.load(version.checkpoint_file, weights_only=True)
    assert checkpoint["artifact_bank_subjects"] == expected
    assert [list(subjects) for subjects, _, _ in calls] == [
        expected["validation"], expected["train"], expected["train"],
    ]
    assert calls[0][1] is not calls[1][1] and calls[1][1] is calls[2][1]
    assert all(fraction == 0.5 for _, _, fraction in calls)
    report = json.loads(
        (version.results_dir / "evaluation_benchmark_v1.json").read_text()
    )
    assert set(report["metrics"]) == {"simulated", "real_motion"}
