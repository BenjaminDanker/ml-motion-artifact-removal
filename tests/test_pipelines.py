import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from config import (
    DenoisingConfig,
    EvaluationConfig,
    PathsConfig,
    PreparationConfig,
    PreprocessingConfig,
    TrainingConfig,
)
from pipelines import (
    denoise_recordings,
    evaluate_denoiser,
    prepare_training_data,
    train_denoiser,
)
from preprocessing.hbo_cache import load_hbo_cache
from simulation.training_pairs import load_training_pairs


@pytest.fixture
def paths(tmp_path: Path) -> PathsConfig:
    return PathsConfig(
        raw_data_dir=tmp_path / "raw",
        hbo_file=tmp_path / "processed/resting_state_hbo.npz",
        training_pairs_file=tmp_path / "processed/training_pairs.npz",
        results_dir=tmp_path / "results",
    )


def test_prepare_train_evaluate_and_denoise(
    tmp_path: Path,
    paths: PathsConfig,
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for subject in (10, 2, 5):
        write_run(paths.raw_data_dir / f"sub-{subject}/nirs/task-Rest_nirs.snirf")

    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Plots should be saved without showing"))
    prep_config = PreparationConfig(paths=paths)
    prepare_training_data.main(prep_config)

    pairs = load_training_pairs(paths.training_pairs_file)
    assert pairs.clean_signals.shape == pairs.noisy_signals.shape == (6, 223)
    assert pairs.artifact_event_mask.shape == (6, 223)
    assert pairs.artifact_event_mask.dtype == bool
    assert pairs.artifact_event_mask.any(axis=1).all()
    np.testing.assert_array_equal(pairs.subject_numbers, [2, 2, 5, 5, 10, 10])
    np.testing.assert_array_equal(pairs.run_numbers, [1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(pairs.channel_numbers, [1, 2, 1, 2, 1, 2])
    assert np.all(np.any(pairs.clean_signals != pairs.noisy_signals, axis=1))

    report = json.loads((paths.results_dir / "preparation.json").read_text())
    assert report["source"] == "snirf"
    assert report["run_count"] == 3
    assert report["sampling_rate_hz"] == 8
    assert report["duration_seconds"] == 222 / 8
    assert all(run["channels_kept"] == 2 and run["conversion_seconds"] > 0 for run in report["runs"])
    assert report["timings"]["pipeline_seconds"] >= report["timings"]["preprocessing_seconds"] > 0
    assert (paths.results_dir / "example_simulated_run.png").is_file()

    cache_paths = replace(paths, raw_data_dir=tmp_path / "missing_raw")
    reuse_config = replace(prep_config, paths=cache_paths, rerun_preprocessing=False)
    prepare_training_data.main(reuse_config)
    cached_pairs = load_training_pairs(paths.training_pairs_file)
    np.testing.assert_array_equal(pairs.clean_signals, cached_pairs.clean_signals)
    np.testing.assert_array_equal(pairs.noisy_signals, cached_pairs.noisy_signals)
    np.testing.assert_array_equal(pairs.artifact_event_mask, cached_pairs.artifact_event_mask)

    training_config = TrainingConfig(
        training_pairs_file=paths.training_pairs_file,
        data_split_file=tmp_path / "outputs/data_split.npz",
        model_file=tmp_path / "models/denoiser.pt",
        results_dir=paths.results_dir,
        train_fraction=0.5,
        val_fraction=0.25,
        window_size=4,
        hidden_size=4,
        batch_size=256,
        num_epochs=1,
        num_workers=0,
    )
    evaluation_config = EvaluationConfig(
        training_pairs_file=training_config.training_pairs_file,
        data_split_file=training_config.data_split_file,
        model_file=training_config.model_file,
        denoised_test_file=tmp_path / "outputs/denoised_test.npz",
        results_dir=paths.results_dir,
        inference_batch_size=64,
    )
    real_dir = tmp_path / "recordings"
    write_run(real_dir / "pruned.snirf")
    short = write_run(tmp_path / "short.snirf", has_stim=False, duration=1)
    write_run(
        real_dir / "subfolder/rest.snirf",
        bad_outside_rest=False,
        bad_wavelength="zero",
        sampling_rate=12,
    )
    denoising_config = DenoisingConfig(
        model_file=training_config.model_file,
        output_dir=paths.results_dir / "denoised",
        inference_batch_size=64,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_denoiser.main(training_config)
        assert not evaluation_config.denoised_test_file.exists()
        assert not (paths.results_dir / "evaluation.json").exists()
        assert not (paths.results_dir / "example_denoising.png").exists()
        evaluate_denoiser.main(evaluation_config)
        denoise_recordings.main([short, real_dir], denoising_config)
    finally:
        torch.set_num_threads(original_threads)

    with np.load(training_config.data_split_file) as split:
        subsets = ("train", "validation", "test")
        np.testing.assert_array_equal(
            np.sort(np.concatenate([split[subset] for subset in subsets])), np.arange(6)
        )
        np.testing.assert_array_equal(
            np.sort(np.concatenate([split[f"{subset}_subjects"] for subset in subsets])), [2, 5, 10]
        )
        test_indices = split["test"]
    with np.load(evaluation_config.denoised_test_file) as output:
        denoised = output["denoised_signals"]
        np.testing.assert_array_equal(output["row_indices"], test_indices)
    assert denoised.shape == (len(test_indices), 223)
    assert np.isfinite(denoised).all()
    np.testing.assert_array_equal(denoised[:, :3], pairs.noisy_signals[test_indices, :3])
    checkpoint = torch.load(training_config.model_file, map_location="cpu", weights_only=True)
    assert checkpoint["window_size"] == 4
    assert checkpoint["hidden_size"] == 4
    assert checkpoint["sampling_rate_hz"] == 8
    assert checkpoint["model_state"]
    assert checkpoint["normalizer"]["std"] > 0

    report = json.loads((paths.results_dir / "training.json").read_text())
    assert report["device"] == "cpu"
    assert report["dataset"]["test"] == {
        "subjects": 1,
        "signals": 2,
        "samples": 446,
        "samples_per_signal": 223,
    }
    assert report["config"]["window_size"] == 4
    assert len(report["losses"]["train"]) == len(report["losses"]["validation"]) == 1
    assert "metrics" not in report
    assert len(report["timings"]["epoch_seconds"]) == 1
    assert report["timings"]["training_seconds"] >= report["timings"]["epoch_seconds"][0] > 0
    assert "inference_seconds" not in report["timings"]
    assert (paths.results_dir / "loss_curve.png").is_file()

    evaluation = json.loads((paths.results_dir / "evaluation.json").read_text())
    assert evaluation["device"] == "cpu"
    assert evaluation["dataset"] == report["dataset"]
    assert evaluation["checkpoint_path"] == str(training_config.model_file)
    residuals = denoised[:, 3:] - pairs.clean_signals[test_indices, 3:]
    assert evaluation["metrics"]["denoised_rmse_m_mm"] == pytest.approx(
        np.sqrt(np.mean(residuals**2))
    )
    near = evaluation["metrics"]["near_artifacts"]
    away = evaluation["metrics"]["away_from_artifacts"]
    assert near["sample_fraction"] + away["sample_fraction"] == pytest.approx(1)
    signal_seconds = evaluation["timings"]["inference_seconds_per_signal"]
    assert len(signal_seconds) == len(test_indices)
    assert evaluation["timings"]["inference_seconds"] >= sum(signal_seconds) > 0
    assert (paths.results_dir / "example_denoising.png").is_file()

    output_dir = denoising_config.output_dir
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


@pytest.mark.parametrize(
    ("missing_file", "stage"),
    [
        ("training_pairs_file", "prepare"),
        ("data_split_file", "train"),
        ("model_file", "train"),
    ],
)
def test_evaluate_names_the_missing_input_and_its_stage(
    tmp_path: Path, missing_file: str, stage: str
) -> None:
    config = EvaluationConfig(
        training_pairs_file=tmp_path / "training_pairs.npz",
        data_split_file=tmp_path / "data_split.npz",
        model_file=tmp_path / "denoiser.pt",
    )
    missing_path = getattr(config, missing_file)
    for path in (config.training_pairs_file, config.data_split_file, config.model_file):
        if path != missing_path:
            path.touch()

    with pytest.raises(FileNotFoundError) as error:
        evaluate_denoiser.main(config)
    assert str(missing_path) in str(error.value)
    assert f"uv run main.py {stage}" in str(error.value)


def test_prepare_aligns_mixed_runs_and_resamples_cached_hbo(
    paths: PathsConfig, write_run: Callable[..., Path]
) -> None:
    write_run(paths.raw_data_dir / "sub-1/nirs/task-Rest_nirs.snirf")
    write_run(paths.raw_data_dir / "sub-2/nirs/task-Resting_nirs.snirf", rest_duration=27)
    prepare_training_data.main(PreparationConfig(paths=paths))
    assert load_training_pairs(paths.training_pairs_file).time.size == 215
    with np.load(paths.hbo_file) as cache:
        np.testing.assert_array_equal(cache["time"], np.tile(np.arange(215) / 8, (2, 1)))

    prepare_training_data.main(
        PreparationConfig(
            paths=replace(paths, raw_data_dir=paths.raw_data_dir / "missing"),
            preprocessing=PreprocessingConfig(target_sampling_rate_hz=4),
            rerun_preprocessing=False,
        )
    )
    pairs = load_training_pairs(paths.training_pairs_file)
    np.testing.assert_array_equal(pairs.time, np.arange(108) / 4)
    report = json.loads((paths.results_dir / "preparation.json").read_text())
    assert report["source"] == "cache"
    assert report["sampling_rate_hz"] == 4
    assert all(run["conversion_seconds"] is None for run in report["runs"])
    assert load_hbo_cache(paths.hbo_file)[0].time.size == 215
