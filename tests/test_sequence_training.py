import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from benchmark.settings import BENCHMARK_V1
from config import SequenceTrainingConfig
from evaluation.sequence import LoadedSequenceDenoiser
from methods.base import Version
from methods.lstm.bidirectional import BidirectionalLSTM
from methods.unet.model import ResidualUNet
from pipelines import evaluate_denoiser, prepare_training_data, train_denoiser
from pipelines.prepared_data import load_prepared_data
from preprocessing.hbo_cache import load_hbo_cache
from simulation.randomized import (
    RandomizedSimulation,
    RandomizedSimulationConfig,
)
from training import sequence, sequence_batches
from training.background import BackgroundSignals
from training.crops import sample_crops
from training.splits import split_signals


@pytest.fixture
def single_torch_thread() -> Iterator[None]:
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_threads)


def test_crops_stay_within_rows_from_training_subjects() -> None:
    subjects = np.repeat([11, 12, 13, 14, 15], 2)
    background = 100 * np.arange(subjects.size)[:, None] + np.arange(9)
    split = split_signals(subjects, 0.6, 0.2, seed=4)
    crops = sample_crops(
        background, split.train, 4, 100, np.random.default_rng(3)
    )
    assert crops.shape == (100, 4)
    rows = crops[:, 0] // 100
    assert set(rows) == set(split.train)
    assert set(subjects[rows]) == set(split.train_subjects)
    assert set(crops[:, 0] % 100) == set(range(6))
    np.testing.assert_array_equal(np.diff(crops, axis=1), np.ones((100, 3)))


def test_offset_free_loss_ignores_each_crops_constant() -> None:
    target = torch.tensor([[0.0, 1.0, 3.0], [3.0, 2.0, 1.0]])
    offsets = torch.tensor([[4.0], [-8.0]])
    imperfect = target.flip(-1)
    assert sequence.demeaned_mse(target + offsets, target).item() == 0
    loss = sequence.demeaned_mse(imperfect, target)
    assert sequence.demeaned_mse(imperfect + offsets, target) == loss


@pytest.mark.usefixtures("single_torch_thread")
@pytest.mark.parametrize("model_factory", [BidirectionalLSTM, ResidualUNet])
@pytest.mark.parametrize("input_channels", [1, 2])
def test_sequence_networks_preserve_arbitrary_lengths(
    model_factory: Callable[..., nn.Module], input_channels: int,
) -> None:
    model = model_factory(input_channels=input_channels).eval()
    with torch.no_grad():
        for length in (1, 15, 22, 24):
            shape = (1, length) if input_channels == 1 else (1, input_channels, length)
            inputs = torch.rand(shape)
            primary = inputs if input_channels == 1 else inputs[:, 0]
            denoised = model(inputs)
            artifact = model(inputs, return_artifact=True)
            assert denoised.shape == primary.shape
            assert torch.isfinite(denoised).all()
            torch.testing.assert_close(denoised, primary - artifact, atol=0, rtol=0)


def test_inference_restores_row_means_and_uses_full_rows() -> None:
    class Roll(nn.Module):
        def forward(self, noisy: torch.Tensor) -> torch.Tensor:
            torch.testing.assert_close(noisy.mean(dim=-1), torch.zeros(1))
            assert noisy.shape == (1, 5)
            return noisy.roll(1, dims=-1)

    signals = np.array([[1, 2, 3, 4, 5], [-1, -3, -5, -7, -9]]) * 1e-4
    denoiser = LoadedSequenceDenoiser(
        Roll(), 1e-4, 8, torch.device("cpu"), (101,)
    )
    timings: list[float] = []
    denoised = denoiser.denoise(signals, 8, signal_seconds=timings)
    assert denoiser.passthrough_samples == 0
    assert denoised.shape == signals.shape
    expected = np.roll(signals, 1, axis=-1)
    np.testing.assert_allclose(denoised, expected, atol=1e-12)
    assert len(timings) == 2


def test_training_keeps_weights_from_best_validation_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Gain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gain = nn.Parameter(torch.tensor(0.5))

        def forward(self, noisy: torch.Tensor) -> torch.Tensor:
            return noisy * self.gain

    time = np.arange(64) / 8
    subjects = np.array([2, 5, 10])
    background = BackgroundSignals(
        time, np.sin(subjects[:, None] + time) * 1e-4, subjects
    )
    split = split_signals(subjects, 0.34, 0.33, seed=42)
    config = SequenceTrainingConfig(
        num_steps=5, validation_interval=2, validation_batches=2,
        batch_size=3, crop_length=32, device="cpu",
    )
    validation_sets = []
    weights = []
    sampled_rows = []
    generators = []
    simulated_probabilities = []
    simulate = sequence_batches.simulate_randomized

    def sample(
        signals: np.ndarray,
        rows: np.ndarray,
        crop_length: int,
        batch_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        sampled_rows.append(rows.tolist())
        generators.append(rng)
        return sample_crops(signals, rows, crop_length, batch_size, rng)

    def simulate_batch(
        crops: np.ndarray,
        rate: float,
        rng: np.random.Generator,
        settings: RandomizedSimulationConfig,
    ) -> RandomizedSimulation:
        simulated_probabilities.append(settings.artifact_lowpass_probability)
        return simulate(crops, rate, rng, settings)

    def validation_loss(
        model: Gain, batches: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> float:
        validation_sets.append(batches)
        weights.append(model.gain.detach().clone())
        zeros = torch.zeros(config.batch_size)
        for noisy, clean in batches:
            for array in (noisy, clean):
                torch.testing.assert_close(
                    array.mean(dim=-1), zeros, atol=1e-6, rtol=0
                )
        return [3.0, 1.0, 2.0][len(weights) - 1]

    monkeypatch.setattr(sequence_batches, "sample_crops", sample)
    monkeypatch.setattr(sequence_batches, "simulate_randomized", simulate_batch)
    monkeypatch.setattr(sequence, "_validation_loss", validation_loss)
    checkpoint_file = tmp_path / "model.pt"
    result = sequence.train(
        background, split, config, Gain, {}, checkpoint_file
    )

    val_rows, train_rows = split.validation.tolist(), split.train.tolist()
    assert sampled_rows == [val_rows] * 2 + [train_rows] * 5
    validation_rng, train_rng = generators[0], generators[2]
    assert validation_rng is not train_rng
    assert generators == [validation_rng] * 2 + [train_rng] * 5
    assert simulated_probabilities == [0.5] * 7
    assert all(batches is validation_sets[0] for batches in validation_sets)
    assert result["steps"] == [2, 4, 5]
    assert result["best_step"] == 4
    assert result["losses"]["validation"] == [3, 1, 2]
    checkpoint = torch.load(checkpoint_file, weights_only=True)
    assert weights[1] != weights[2]
    torch.testing.assert_close(checkpoint["model_state"]["gain"], weights[1])


@pytest.mark.usefixtures("single_torch_thread")
@pytest.mark.parametrize(
    ("name", "model_settings", "workers"),
    [
        ("lstm_v2", {"hidden_size": 4}, None),
        ("unet_v1", {"widths": (8, 16, 24, 32)}, 1),
    ],
)
def test_sequence_prepare_train_and_evaluate(
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    name: str,
    model_settings: dict[str, int | tuple[int, ...]],
    workers: int | None,
) -> None:
    registered = version_at(name)
    config = SequenceTrainingConfig(
        num_steps=3, validation_interval=2, validation_batches=2,
        batch_size=2, crop_length=31, device="cpu",
        step_seeded_batches=workers is not None,
    )
    version = replace(
        registered,
        training=config,
        evaluation=replace(registered.evaluation, device="cpu"),
        **model_settings,
    )
    paths = version.preparation.paths
    benchmark = replace(
        BENCHMARK_V1, paths=paths, subjects=(2,), sampling_rate_hz=8
    )
    for subject in (2, 5, 10):
        folder = paths.raw_data_dir / f"sub-{subject}/nirs"
        write_run(folder / "task-Rest_nirs.snirf")
    motion_folder = paths.raw_data_dir / "sub-2/nirs"
    write_run(motion_folder / "task-Motion_nirs.snirf", has_stim=False)
    events = motion_folder / "task-Motion_events.tsv"
    events.write_text("onset\n12\n", encoding="utf-8")

    prepare_training_data.main(version, benchmark)
    assert not version.training_pairs_file.exists()
    background, split = load_prepared_data(version)
    assert isinstance(background, BackgroundSignals)
    runs = load_hbo_cache(version.preparation.hbo_cache_file)
    expected_background = np.vstack([run.hbo.T for run in runs])
    np.testing.assert_array_equal(background.signals, expected_background)
    np.testing.assert_array_equal(
        background.subject_numbers, [2, 2, 5, 5, 10, 10]
    )
    assert split.test_subjects.tolist() == [2]

    train_denoiser.main(version, benchmark, workers=workers)
    checkpoint = torch.load(version.checkpoint_file, weights_only=True)
    assert checkpoint["crop_length"] == config.crop_length
    assert checkpoint["scale"] == config.scale
    assert checkpoint["sampling_rate_hz"] == 8
    assert checkpoint["train_subjects"] == sorted(split.train_subjects)
    assert model_settings.items() <= checkpoint["model_settings"].items()
    training = json.loads((version.results_dir / "training.json").read_text())
    assert training["steps"] == [2, 3]
    losses = training["losses"]
    assert len(losses["train"]) == len(losses["validation"]) == 2
    best_check = np.argmin(losses["validation"])
    assert training["best_step"] == training["steps"][best_check]
    assert len(training["timings"]["check_seconds"]) == 2
    assert training["workers"] == (workers or 0)
    assert training["timings"]["steps_per_second"] > 0
    assert "workers" not in training["settings"]["training"]
    if workers:
        assert training["settings"]["training"]["step_seeded_batches"] is True
    assert (version.results_dir / "loss_curve.png").is_file()

    evaluate_denoiser.main(version, benchmark)
    loaded = registered.load(version.evaluation)
    with np.load(version.denoised_benchmark_file) as output:
        denoised, noisy = output["denoised_signals"], output["noisy_signals"]
        assert denoised.shape == noisy.shape == (2, 223)
        assert not np.array_equal(denoised[:, 0], noisy[:, 0])
        np.testing.assert_array_equal(loaded.denoise(noisy, 8), denoised)
    with np.load(version.denoised_motion_file) as recording:
        np.testing.assert_array_equal(
            recording["run_0_reference"], recording["run_0_preprocessed"]
        )
    report_file = version.results_dir / "evaluation_benchmark_v1.json"
    evaluation = json.loads(report_file.read_text())
    assert evaluation["benchmark"] == benchmark.name
    simulated = evaluation["metrics"]["simulated"]["output"]
    assert simulated["offset_free_rmse_m_mm"] > 0

    with pytest.raises(ValueError, match="checkpoint expects 8 Hz"):
        evaluate_denoiser.main(version, replace(benchmark, sampling_rate_hz=9))
    checkpoint["train_subjects"] = split.test_subjects.tolist()
    torch.save(checkpoint, version.checkpoint_file)
    with pytest.raises(ValueError, match="training subjects of the current split"):
        evaluate_denoiser.main(version, benchmark)
