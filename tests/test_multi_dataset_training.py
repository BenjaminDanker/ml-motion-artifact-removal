import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import main as cli
from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2, BENCHMARK_V3
from datasets import ds005929, ds006377, ds007420
from datasets.bids import events_path
from methods.sequence import SequenceVersion
from pipelines import (
    evaluate_denoiser,
    list_versions,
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
            hbo, hbr, labels, wavelengths = background.crop_run(
                name, run.subject_number, run.run_number, 5, 10
            )
            np.testing.assert_array_equal(hbo, run.hbo[5:15].T)
            np.testing.assert_array_equal(hbr, run.hbr[5:15].T)
            np.testing.assert_array_equal(labels, run.channel_labels)
            np.testing.assert_array_equal(wavelengths, run.wavelengths)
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


@pytest.mark.parametrize(("name", "dimensions", "wrong_mode"), [
    ("lstm_v5", {"hidden_size": 4}, "noisy"),
    ("unet_v6", {"widths": (8, 16)}, "tddr-first"),
])
def test_hybrid_prepare_train_evaluate(
    sequence_inputs: SequenceVersion,
    version_at: Callable[[str], SequenceVersion],
    write_run: Callable[..., Path],
    name: str,
    dimensions: dict[str, int | tuple[int, ...]],
    wrong_mode: str,
) -> None:
    registered = version_at(name)
    version = replace(
        registered, background_sampling_rate_hz=8, training=sequence_inputs.training,
        evaluation=replace(registered.evaluation, device="cpu"), **dimensions,
    )
    paths = version.preparation.paths
    original_split = split_signals(np.arange(1, 6), 0.8, 0.1, 42)
    subjects = tuple(map(int, original_split.test_subjects))
    benchmark = replace(
        BENCHMARK_V1, paths=paths, subjects=subjects, sampling_rate_hz=8,
    )
    motion = write_run(
        paths.raw_data_dir / f"sub-{subjects[0]}/nirs/task-Motion_nirs.snirf",
        has_stim=False,
    )
    events_path(motion).write_text("onset\n12\n")

    prepare_training_data.main(version, benchmark)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_denoiser.main(version, benchmark)
        evaluate_denoiser.main(version, benchmark)
    finally:
        torch.set_num_threads(threads)

    checkpoint = torch.load(version.checkpoint_file, weights_only=True)
    assert checkpoint["input_mode"] == version.input_mode
    channels = checkpoint["model_settings"].get("input_channels", 1)
    assert channels == version.input_channels
    loaded = version.load(version.evaluation)
    expected_window = checkpoint["crop_length"] if version.windowed_inference else None
    assert loaded.window_length == expected_window
    with np.load(version.denoised_benchmark_file) as output:
        denoised, noisy = output["denoised_signals"], output["noisy_signals"]
        assert denoised.shape == noisy.shape
        assert not np.array_equal(denoised, noisy)
    report = json.loads(
        (version.results_dir / "evaluation_benchmark_v1.json").read_text()
    )
    assert report["checkpoint_path"] == str(version.checkpoint_file)
    assert set(report["metrics"]) == {"simulated", "real_motion"}
    wrong_version = replace(version, input_mode=wrong_mode)
    with pytest.raises(ValueError, match="has input mode .* Expected"):
        wrong_version.load(version.evaluation)


def test_windowed_version_reuses_checkpoint_and_checks_prepared_split(
    sequence_inputs: SequenceVersion,
    version_at: Callable[[str], SequenceVersion],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = replace(version_at("unet_v2"), background_sampling_rate_hz=8)
    version = replace(
        version_at("unet_v4"), background_sampling_rate_hz=8,
        evaluation=replace(original.evaluation, device="cpu"),
    )
    assert version == replace(
        original, name=version.name, training=None, checkpoint_source=original.name,
        windowed_inference=True, evaluation=version.evaluation,
    )
    original_subjects = split_signals(np.arange(1, 6), 0.8, 0.1, 42)
    benchmark = replace(
        BENCHMARK_V1, paths=sequence_inputs.preparation.paths, sampling_rate_hz=8,
        subjects=tuple(map(int, original_subjects.test_subjects)),
    )
    prepare_training_data.main(original, benchmark)
    prepare_training_data.main(version, benchmark)
    _, original_split = load_prepared_data(original)
    _, split = load_prepared_data(version)
    for dataset in original_split:
        np.testing.assert_array_equal(
            split[dataset].train_subjects, original_split[dataset].train_subjects
        )
    assert version.checkpoint_file == original.checkpoint_file
    with pytest.raises(FileNotFoundError, match=f"train {original.name}"):
        version.load(version.evaluation)

    factory, _ = original.model_spec()
    settings = {"widths": (8, 16)}
    checkpoint = {
        "model_state": factory(**settings).state_dict(), "model_settings": settings,
        "scale": 1e-4, "crop_length": 32, "sampling_rate_hz": 8,
        "train_subjects_by_dataset": {
            name: sorted(subset.train_subjects.tolist())
            for name, subset in original_split.items()
        },
    }
    torch.save(checkpoint, original.checkpoint_file)
    contents = original.checkpoint_file.read_bytes()
    train_denoiser.main(version)
    assert "reuses the unet_v2_two-datasets checkpoint" in capsys.readouterr().out
    assert original.checkpoint_file.read_bytes() == contents
    assert not (version.results_dir / "model.pt").exists()
    with pytest.raises(NotImplementedError, match="has no training step"):
        version.train(*load_prepared_data(version))

    calls: list[str] = []
    monkeypatch.setattr(
        prepare_training_data, "main", lambda _version: calls.append("prepare")
    )
    monkeypatch.setattr(train_denoiser, "main", lambda _version: calls.append("train"))
    monkeypatch.setattr(
        evaluate_denoiser, "main", lambda _version, _benchmark: calls.append("evaluate")
    )
    monkeypatch.setattr(sys, "argv", ["main.py", "all", version.name])
    cli.main()
    assert calls == ["prepare", "evaluate"]

    list_versions.main([version])
    status = capsys.readouterr().out
    assert f"trainable: no | checkpoint: {original.name}" in status
    assert "inference: windowed" in status and "model.pt" in status
    method = evaluate_denoiser._load_method(version, benchmark)
    assert method.window_length == checkpoint["crop_length"]
    checkpoint["train_subjects_by_dataset"][ds007420.NAME] = []
    torch.save(checkpoint, original.checkpoint_file)
    with pytest.raises(ValueError, match="training subjects of the current split"):
        evaluate_denoiser._load_method(version, benchmark)


def test_real_artifact_prepare_train_evaluate_uses_disjoint_cached_banks(
    sequence_inputs: SequenceVersion,
    version_at: Callable[[str], SequenceVersion],
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import sequence_batches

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
    simulate = sequence_batches.simulate_with_artifact_bank

    def track(
        background: np.ndarray, rate: float, rng: np.random.Generator,
        config: RandomizedSimulationConfig, *,
        bank: ArtifactBank, fraction: float,
    ) -> RandomizedSimulation:
        calls.append((bank.subjects, rng, fraction))
        return simulate(background, rate, rng, config, bank=bank, fraction=fraction)

    monkeypatch.setattr(sequence_batches, "simulate_with_artifact_bank", track)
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


@pytest.mark.parametrize(("name", "dimensions", "returns_hbr"), [
    ("lstm_v7", {"hidden_size": 4}, True),
    ("unet_v7", {"widths": (8, 16, 24, 32)}, True),
    ("mcunet_v1", {"widths": (8, 16, 24, 32), "channels_per_crop": 2}, True),
    ("unet_v8", {"widths": (8, 16, 24, 32)}, False),
    ("lstm_v8", {"hidden_size": 4}, False),
    ("unet_v9", {"widths": (8, 16, 24, 32)}, False),
])
def test_new_sequences_prepare_train_evaluate_v3(
    sequence_inputs: SequenceVersion,
    version_at: Callable[[str], SequenceVersion],
    write_run: Callable[..., Path],
    name: str,
    dimensions: dict[str, int | tuple[int, ...]],
    returns_hbr: bool,
) -> None:
    registered = version_at(name)
    training = registered.training
    assert training is not None
    version = replace(
        registered,
        background_sampling_rate_hz=sequence_inputs.background_sampling_rate_hz,
        training=replace(
            training, crop_length=32, batch_size=2, num_steps=2,
            cosine_warmup_steps=None if training.cosine_warmup_steps is None else 1,
            validation_batches=1, device="cpu",
        ),
        evaluation=replace(registered.evaluation, device="cpu"),
        **dimensions,
    )
    paths = version.preparation.paths
    split = split_signals(np.arange(1, 6), 0.8, 0.1, 42)
    subjects = tuple(map(int, split.test_subjects))
    benchmark = replace(BENCHMARK_V3, paths=paths, subjects=subjects, sampling_rate_hz=8)
    motion = write_run(
        paths.raw_data_dir / f"sub-{subjects[0]}/nirs/task-Motion_nirs.snirf",
        has_stim=False,
    )
    events_path(motion).write_text("onset\n12\n")
    added_motion = write_run(
        paths.dataset_root(ds005929.NAME) / "sub-1/ses-1/nirs/task-MA_run-01_nirs.snirf",
        has_stim=False, sampling_rate=50,
    )
    with h5py.File(added_motion, "r+") as file:
        for key, values in file["nirs/probe"].items():
            if "Pos" in key:
                values[...] = values[...] / 10
    events_path(added_motion).write_text("onset\tduration\ttrial_type\n12\t10\tNod\n")

    prepare_training_data.main(version, benchmark)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_denoiser.main(version, benchmark)
        evaluate_denoiser.main(version, benchmark)
    finally:
        torch.set_num_threads(threads)

    report = json.loads((version.results_dir / "evaluation_benchmark_v3.json").read_text())
    assert ("simulated_hbr" in report["metrics"]) == returns_hbr
    with np.load(version.processed_dir / "denoised_benchmark_v3.npz") as output:
        assert output["run_0_denoised_signals"].shape == output["run_0_noisy_signals"].shape
        if returns_hbr:
            corrected = output["run_0_denoised_hbr"]
            assert corrected.shape == output["run_0_noisy_hbr"].shape
            assert not np.array_equal(corrected, output["run_0_noisy_hbr"])
    if version.channels_per_crop is not None:
        training_report = json.loads((version.results_dir / "training.json").read_text())
        assert training_report["skipped_runs"] == {
            name: {"ds006377": 0, "ds007420": 0} for name in ("train", "validation")
        }
