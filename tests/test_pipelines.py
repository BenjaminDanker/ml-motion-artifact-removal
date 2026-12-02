import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from benchmark.settings import BENCHMARK_V1, BenchmarkConfig
from config import LSTMTrainingConfig
from methods.base import Version
from pipelines import (
    compare_evaluations,
    denoise_recordings,
    evaluate_denoiser,
    list_versions,
    prepare_training_data,
    reporting,
    train_denoiser,
)
from preprocessing.hbo_cache import load_hbo_cache
from simulation.training_pairs import load_training_pairs
from training.splits import load_split, save_split


def test_prepare_train_evaluate_and_denoise(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    version = version_at("lstm_v1")
    version = replace(
        version,
        training=LSTMTrainingConfig(
            window_size=4, hidden_size=4, batch_size=256, num_epochs=1, num_workers=0
        ),
        evaluation=replace(version.evaluation, inference_batch_size=64),
        denoising=replace(version.denoising, inference_batch_size=64),
    )
    tddr = version_at("tddr_v1")
    raw_data_dir = version.preparation.paths.raw_data_dir
    for subject in (10, 2, 5):
        write_run(raw_data_dir / f"sub-{subject}/nirs/task-Rest_nirs.snirf")

    benchmark = replace(
        BENCHMARK_V1, paths=version.preparation.paths, subjects=(2,), sampling_rate_hz=8
    )
    motion = raw_data_dir / "sub-2/nirs/task-Motion_nirs.snirf"
    write_run(motion, has_stim=False)
    motion.with_name("task-Motion_events.tsv").write_text(
        "onset\tduration\n12\t1\n", encoding="utf-8"
    )

    monkeypatch.setattr(
        plt, "show", lambda: pytest.fail("Plots should be saved without showing")
    )
    prepare_training_data.main(version, benchmark)

    pairs = load_training_pairs(version.training_pairs_file)
    assert pairs.clean_signals.shape == pairs.noisy_signals.shape == (6, 223)
    assert pairs.artifact_event_mask.shape == (6, 223)
    assert pairs.artifact_event_mask.dtype == bool
    assert pairs.artifact_event_mask.any(axis=1).all()
    np.testing.assert_array_equal(pairs.subject_numbers, [2, 2, 5, 5, 10, 10])
    np.testing.assert_array_equal(pairs.run_numbers, [1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(pairs.channel_numbers, [1, 2, 1, 2, 1, 2])
    assert np.all(np.any(pairs.clean_signals != pairs.noisy_signals, axis=1))

    preparation = json.loads((version.results_dir / "preparation.json").read_text())
    assert preparation["source"] == "snirf"
    assert preparation["run_count"] == 3
    assert preparation["sampling_rate_hz"] == 8
    assert preparation["duration_seconds"] == 222 / 8
    assert all(
        run["channels_kept"] == 2 and run["conversion_seconds"] > 0
        for run in preparation["runs"]
    )
    timings = preparation["timings"]
    assert timings["pipeline_seconds"] >= timings["preprocessing_seconds"] > 0
    assert (version.results_dir / "example_simulated_run.png").is_file()

    split = load_split(version.data_split_file)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([split.train, split.validation, split.test])),
        np.arange(6),
    )
    np.testing.assert_array_equal(
        np.sort(np.concatenate([
            split.train_subjects, split.validation_subjects, split.test_subjects
        ])),
        [2, 5, 10],
    )
    assert split.test_subjects.tolist() == [2]

    real_dir = tmp_path / "recordings"
    write_run(real_dir / "pruned.snirf")
    short = write_run(tmp_path / "short.snirf", has_stim=False, duration=1)
    write_run(
        real_dir / "subfolder/rest.snirf",
        bad_outside_rest=False,
        bad_wavelength="zero",
        sampling_rate=12,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        saved_split = version.data_split_file.read_bytes()
        train_denoiser.main(version, benchmark)
        assert version.data_split_file.read_bytes() == saved_split
        assert not version.denoised_benchmark_file.exists()
        assert not (version.results_dir / "evaluation_benchmark_v1.json").exists()
        assert not (version.results_dir / "example_denoising_benchmark_v1.png").exists()
        evaluate_denoiser.main(version, benchmark)
        denoise_recordings.main(version, [short, real_dir])
    finally:
        torch.set_num_threads(original_threads)

    with np.load(version.denoised_benchmark_file) as output:
        denoised = output["denoised_signals"]
        noisy = output["noisy_signals"]
        clean = output["clean_signals"]
        np.testing.assert_array_equal(output["subject_numbers"], [2, 2])
    assert denoised.shape == (2, 223)
    assert np.isfinite(denoised).all()
    assert not np.array_equal(clean, pairs.clean_signals[split.test])
    np.testing.assert_array_equal(denoised[:, :3], noisy[:, :3])
    with np.load(version.denoised_motion_file) as recording:
        np.testing.assert_array_equal(recording["run_0_time"], np.arange(272) / 8)
        np.testing.assert_array_equal(recording["run_0_channel_labels"], ["S1D1", "S2D1"])
        assert recording["run_0_movement"][12 * 8]
        assert recording["run_0_quiet"][27 * 8]
        assert not np.array_equal(recording["run_0_reference"], recording["run_0_preprocessed"])
        np.testing.assert_array_equal(
            recording["run_0_denoised"][:, :3], recording["run_0_preprocessed"][:, :3]
        )
    checkpoint = torch.load(
        version.checkpoint_file, map_location="cpu", weights_only=True
    )
    assert checkpoint["window_size"] == 4
    assert checkpoint["hidden_size"] == 4
    assert checkpoint["sampling_rate_hz"] == 8
    assert checkpoint["train_subjects"] == sorted(split.train_subjects.tolist())
    assert checkpoint["model_state"]
    assert checkpoint["normalizer"]["std"] > 0

    training = json.loads((version.results_dir / "training.json").read_text())
    assert training["device"] == "cpu"
    assert training["dataset"]["test"] == {
        "subjects": 1,
        "signals": 2,
        "samples": 446,
        "samples_per_signal": 223,
    }
    assert training["settings"]["training"]["window_size"] == 4
    losses = training["losses"]
    assert len(losses["train"]) == len(losses["validation"]) == 1
    assert "metrics" not in training
    timings = training["timings"]
    assert len(timings["epoch_seconds"]) == 1
    assert timings["training_seconds"] >= timings["epoch_seconds"][0] > 0
    assert "inference_seconds" not in timings
    assert (version.results_dir / "loss_curve.png").is_file()

    evaluation = json.loads((version.results_dir / "evaluation_benchmark_v1.json").read_text())
    assert evaluation["device"] == "cpu"
    assert evaluation["benchmark"] == "benchmark_v1"
    assert evaluation["benchmark_settings"]["sampling_rate_hz"] == 8
    assert evaluation["dataset"]["simulated_signals"] == 2
    assert evaluation["checkpoint_path"] == str(version.checkpoint_file)
    residuals = denoised[:, 19:] - clean[:, 19:]
    residuals -= residuals.mean(axis=1, keepdims=True)
    simulated_scores = evaluation["metrics"]["simulated"]
    assert simulated_scores["output"]["offset_free_rmse_m_mm"] == pytest.approx(
        np.sqrt(np.mean(residuals**2))
    )
    assert simulated_scores["per_subject"]["2"]["output"] == simulated_scores["output"]
    motion_scores = evaluation["metrics"]["real_motion"]
    assert motion_scores["uncorrected"]["clean_stretches_kept_r"] == pytest.approx(1)
    assert motion_scores["per_subject"]["2"]["output"] == motion_scores["output"]
    signal_seconds = evaluation["timings"]["inference_seconds_per_signal"]
    assert len(signal_seconds) == 4
    assert evaluation["timings"]["inference_seconds"] >= sum(signal_seconds) > 0
    assert (version.results_dir / "example_denoising_benchmark_v1.png").is_file()
    assert (version.results_dir / "example_real_motion_benchmark_v1.png").is_file()

    for report in (preparation, training, evaluation):
        assert report["version"] == version.name
        assert report["family"] == version.family
        assert report["benchmark"] == benchmark.name
        assert report["settings"] == preparation["settings"]
        assert set(report["settings"]) == {
            "preparation", "training", "evaluation", "denoising"
        }
        git = report["git"]
        if git["head"] is not None:
            assert len(git["head"]) in (40, 64)
            int(git["head"], 16)
        assert git["dirty"] is None or isinstance(git["dirty"], bool)

    output_dir = version.results_dir / "denoised"
    assert {path.name for path in output_dir.iterdir()} == {
        "rest_denoised.npz", "rest_denoised.png"
    }
    with np.load(output_dir / "rest_denoised.npz") as recording:
        time = recording["time"]
        preprocessed_hbo = recording["preprocessed_hbo"]
        denoised_hbo = recording["denoised_hbo"]
        assert recording["sampling_rate_hz"] == 8
        np.testing.assert_array_equal(time, np.arange(34 * 8) / 8)
        np.testing.assert_array_equal(recording["channel_labels"], ["S1D1"])
    assert preprocessed_hbo.shape == denoised_hbo.shape == (time.size, 1)
    assert np.isfinite(denoised_hbo).all()
    np.testing.assert_array_equal(denoised_hbo[:3], preprocessed_hbo[:3])
    assert np.any(denoised_hbo[3:] != preprocessed_hbo[3:])
    stdout = capsys.readouterr().out
    assert f"Skipped {short}: Too few samples for HbO preprocessing." in stdout
    assert f"Skipped {real_dir / 'pruned.snirf'}: no channels survived" in stdout
    assert "Denoising took" in stdout

    evaluate_denoiser.main(tddr, benchmark)
    assert not tddr.training_pairs_file.exists()
    prepare_training_data.main(tddr, benchmark)
    tddr_pairs = load_training_pairs(tddr.training_pairs_file)
    for field in fields(pairs):
        np.testing.assert_array_equal(
            getattr(pairs, field.name), getattr(tddr_pairs, field.name)
        )
    tddr_split = load_split(tddr.data_split_file)
    for field in fields(split):
        np.testing.assert_array_equal(
            getattr(split, field.name), getattr(tddr_split, field.name)
        )
    tddr_preparation = json.loads((tddr.results_dir / "preparation.json").read_text())
    assert tddr_preparation["source"] == "cache"
    assert tddr_preparation["hbo_cache_file"] == preparation["hbo_cache_file"]

    with np.load(tddr.denoised_benchmark_file) as output:
        np.testing.assert_array_equal(output["noisy_signals"], noisy)
        assert output["denoised_signals"].shape == denoised.shape
        assert np.isfinite(output["denoised_signals"]).all()
    tddr_evaluation = json.loads((tddr.results_dir / "evaluation_benchmark_v1.json").read_text())
    assert tddr_evaluation["settings"]["training"] is None
    assert tddr_evaluation["checkpoint_path"] is None
    assert tddr_evaluation["dataset"] == evaluation["dataset"]
    assert tddr_evaluation["benchmark_inputs"] == evaluation["benchmark_inputs"]
    for part in ("simulated", "real_motion"):
        assert (
            tddr_evaluation["metrics"][part]["uncorrected"]
            == evaluation["metrics"][part]["uncorrected"]
        )
    assert not tddr.checkpoint_file.exists()

    capsys.readouterr()
    compare_evaluations.main(
        results_root=benchmark.paths.results_root, benchmark=benchmark.name
    )
    table = (
        benchmark.paths.results_root / f"comparison_{benchmark.name}.md"
    ).read_text()
    assert capsys.readouterr().out == table
    assert table.index("Uncorrected input") < table.index(version.name) < table.index(tddr.name)
    assert "Error vs clean, offset-free (M·mm, lower is better)" in table
    assert "Error near artifacts" in table and "Error away from artifacts" in table
    assert "Shape match with clean" in table and "HRF amplitude error" in table
    assert "Real motion left in" in table and "Real clean stretches kept" in table
    list_versions.main([version, tddr, version_at("none_v1")])
    lstm_status, tddr_status, none_status = capsys.readouterr().out.splitlines()
    assert "trainable: yes" in lstm_status and "model.pt" in lstm_status
    assert "denoised/" in lstm_status
    assert "trainable: no" in tddr_status and "evaluation_benchmark_v1.json" in tddr_status
    assert "model.pt" not in tddr_status
    assert none_status.endswith("outputs: shared HbO cache")


def test_classical_training_is_a_no_op(
    version_at: Callable[[str], Version], capsys: pytest.CaptureFixture[str]
) -> None:
    version = version_at("tddr_v1")
    train_denoiser.main(version)
    assert not version.processed_dir.exists()
    assert not version.results_dir.exists()
    assert f"{version.name}: nothing to train." in capsys.readouterr().out

    main_path = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run(
        [sys.executable, str(main_path), "train", "tddr_v1"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    assert f"{version.name}: nothing to train." in result.stdout


@pytest.mark.parametrize("missing_file", ["training_pairs_file", "data_split_file"])
@pytest.mark.parametrize("stage", [evaluate_denoiser, train_denoiser])
def test_stages_name_missing_preparation_outputs(
    version_at: Callable[[str], Version], missing_file: str, stage: ModuleType
) -> None:
    version = version_at("lstm_v1")
    missing_path = getattr(version, missing_file)
    version.processed_dir.mkdir(parents=True)
    for path in (version.training_pairs_file, version.data_split_file):
        if path != missing_path:
            path.touch()

    with pytest.raises(FileNotFoundError) as error:
        stage.main(version)
    assert str(missing_path) in str(error.value)
    assert f"uv run main.py prepare {version.name}" in str(error.value)


@pytest.fixture
def prepared_lstm(
    version_at: Callable[[str], Version], write_run: Callable[..., Path]
) -> Version:
    version = version_at("lstm_v1")
    version = replace(version, evaluation=replace(version.evaluation, device="cpu"))
    raw_data_dir = version.preparation.paths.raw_data_dir
    for subject in (1, 2, 3):
        write_run(raw_data_dir / f"sub-{subject}/nirs/task-Rest_nirs.snirf")
    prepare_training_data.main(version)
    return version


def test_evaluate_requires_the_version_checkpoint_and_a_matching_split(
    prepared_lstm: Version,
) -> None:
    version = prepared_lstm
    with pytest.raises(
        FileNotFoundError, match=f"Checkpoint.*train {version.name}"
    ) as error:
        evaluate_denoiser.main(version)
    assert str(version.checkpoint_file) in str(error.value)

    split = load_split(version.data_split_file)
    mismatched_split = replace(split, signal_subjects=split.signal_subjects[::-1])
    save_split(mismatched_split, version.data_split_file)
    with pytest.raises(ValueError, match=f"no longer matches.*prepare {version.name}"):
        evaluate_denoiser.main(version)


@pytest.mark.parametrize(
    "has_train_subjects", [True, False], ids=["different", "missing"]
)
def test_evaluate_requires_checkpoint_training_subjects_to_match_the_split(
    prepared_lstm: Version,
    save_checkpoint: Callable[..., None],
    has_train_subjects: bool,
) -> None:
    version = prepared_lstm
    split = load_split(version.data_split_file)
    subjects = split.test_subjects.tolist() if has_train_subjects else None
    save_checkpoint(version, window=4, train_subjects=subjects)

    with pytest.raises(
        ValueError, match=f"training subjects of the current split.*train {version.name}"
    ):
        evaluate_denoiser.main(version, replace(BENCHMARK_V1, sampling_rate_hz=8))
    assert not version.denoised_benchmark_file.exists()
    assert not (version.results_dir / "evaluation_benchmark_v1.json").exists()


def test_evaluate_rejects_passthrough_longer_than_skip_leading_samples(
    prepared_lstm: Version, save_checkpoint: Callable[..., None]
) -> None:
    version = prepared_lstm
    benchmark = replace(BENCHMARK_V1, sampling_rate_hz=8, skip_leading_samples=3)
    split = load_split(version.data_split_file)
    save_checkpoint(version, window=5, train_subjects=split.train_subjects.tolist())

    with pytest.raises(
        ValueError, match="first 4 samples.*skips only 3.*skip_leading_samples"
    ):
        evaluate_denoiser.main(version, benchmark)
    assert not version.denoised_benchmark_file.exists()


def test_evaluate_rejects_checkpoint_sampling_rate_mismatch(
    prepared_lstm: Version, save_checkpoint: Callable[..., None]
) -> None:
    split = load_split(prepared_lstm.data_split_file)
    save_checkpoint(prepared_lstm, rate=8, window=4, train_subjects=split.train_subjects.tolist())

    with pytest.raises(ValueError, match="checkpoint expects 8 Hz, but benchmark_v3 uses"):
        evaluate_denoiser.main(prepared_lstm)


@pytest.mark.parametrize("subject", [2, 3], ids=["validation", "training"])
def test_prepare_rejects_benchmark_subject_in_training_or_validation(
    version_at: Callable[[str], Version], write_run: Callable[..., Path], subject: int
) -> None:
    version = version_at("lstm_v1")
    paths = version.preparation.paths
    for number in (1, 2, 3):
        write_run(paths.raw_data_dir / f"sub-{number}/nirs/task-Rest_nirs.snirf")
    benchmark = BenchmarkConfig(paths=paths, subjects=(subject,), sampling_rate_hz=8)

    with pytest.raises(ValueError, match=r"benchmark_v1 test subjects .*training or validation"):
        prepare_training_data.main(version, benchmark)
    assert not version.training_pairs_file.exists()
    assert not version.data_split_file.exists()


def test_hbo_cache_distinguishes_raw_dataset_paths_with_the_same_basename(
    version_at: Callable[[str], Version], tmp_path: Path
) -> None:
    preparation = version_at("lstm_v1").preparation
    raw = preparation.paths.raw_data_dir
    other_raw = tmp_path / "alternate" / raw.name
    raw.mkdir()
    other_raw.mkdir(parents=True)
    other_preparation = replace(
        preparation, paths=replace(preparation.paths, raw_data_dir=other_raw)
    )

    assert other_preparation.hbo_cache_file != preparation.hbo_cache_file


def test_prepare_caches_each_preprocessing_grid_and_can_force_a_rerun(
    version_at: Callable[[str], Version], write_run: Callable[..., Path]
) -> None:
    version = version_at("lstm_v1")
    preparation = version.preparation
    raw = preparation.paths.raw_data_dir
    write_run(raw / "sub-1/nirs/task-Rest_nirs.snirf")
    write_run(raw / "sub-2/nirs/task-Resting_nirs.snirf", rest_duration=27)
    write_run(raw / "sub-3/nirs/task-Rest_nirs.snirf", sampling_rate=12)
    prepare_training_data.main(version)
    assert load_training_pairs(version.training_pairs_file).time.size == 215
    with np.load(preparation.hbo_cache_file) as cache:
        np.testing.assert_array_equal(
            cache["time"], np.tile(np.arange(215) / 8, (3, 1))
        )

    target = replace(
        preparation,
        preprocessing=replace(preparation.preprocessing, target_sampling_rate_hz=7.7),
    )
    target_version = replace(version, preparation=target)
    prepare_training_data.main(target_version)
    assert target.hbo_cache_file != preparation.hbo_cache_file
    assert target.hbo_cache_file.name.startswith(f"{raw.name}-")
    assert load_hbo_cache(preparation.hbo_cache_file)[0].time.size == 215
    expected = load_training_pairs(version.training_pairs_file)
    np.testing.assert_array_equal(expected.time, np.arange(206) / 7.7)

    prepare_training_data.main(target_version)
    cached = load_training_pairs(version.training_pairs_file)
    for field in fields(expected):
        np.testing.assert_array_equal(
            getattr(cached, field.name), getattr(expected, field.name)
        )
    report = json.loads((version.results_dir / "preparation.json").read_text())
    assert report["source"] == "cache"
    assert all(run["conversion_seconds"] is None for run in report["runs"])

    forced_version = replace(
        target_version, preparation=replace(target, rerun_preprocessing=True)
    )
    prepare_training_data.main(forced_version)
    forced_report = json.loads((version.results_dir / "preparation.json").read_text())
    assert forced_report["source"] == "snirf"
    assert forced_report["hbo_cache_file"] == report["hbo_cache_file"]
    assert target.hbo_cache_file.is_file()


def test_reports_use_null_when_git_is_unavailable(
    version_at: Callable[[str], Version], monkeypatch: pytest.MonkeyPatch
) -> None:
    version = version_at("none_v1")
    monkeypatch.setenv("PATH", "")
    reporting.write_report(version, "preparation", {})
    report = json.loads((version.results_dir / "preparation.json").read_text())
    assert report["git"] == {"head": None, "dirty": None}
