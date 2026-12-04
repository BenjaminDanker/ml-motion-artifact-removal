from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from config import SequenceTrainingConfig
from evaluation.sequence import LoadedSequenceDenoiser
from methods.sequence_inputs import SequenceInputMode
from methods.tddr.batch import tddr_batch
from simulation.randomized import RandomizedSimulation, RandomizedSimulationConfig
from training import sequence, sequence_batches
from training.background import BackgroundSignals
from training.normalization import center_and_scale
from training.splits import split_signals


@pytest.mark.parametrize("mode", ["tddr-first", "tddr-input"])
def test_training_batches_match_input_mode_and_keep_clean_target(
    mode: SequenceInputMode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SequenceTrainingConfig(
        num_steps=1, batch_size=2, crop_length=32, validation_batches=1, device="cpu",
    )
    time = np.arange(config.crop_length) / 8
    clean = np.stack((30e-6 * np.sin(time), 40e-6 * np.cos(time)))
    noisy = clean + 200e-6 * (time > 2)
    corrected = tddr_batch(noisy, 8)
    corrected_scaled, _ = center_and_scale(corrected, config.scale)
    noisy_scaled, _ = center_and_scale(noisy, config.scale)
    clean_scaled, _ = center_and_scale(clean, config.scale)
    expected = (
        corrected_scaled if mode == "tddr-first"
        else np.stack((noisy_scaled, corrected_scaled), axis=1)
    )
    primary_scaled = corrected_scaled if mode == "tddr-first" else noisy_scaled
    losses: list[torch.Tensor] = []

    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gain = nn.Parameter(torch.tensor(0.5))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            torch.testing.assert_close(inputs, torch.from_numpy(expected))
            primary = inputs if inputs.ndim == 2 else inputs[:, 0]
            return primary * self.gain

    def simulate(
        crops: np.ndarray, rate: float, rng: np.random.Generator,
        settings: RandomizedSimulationConfig,
    ) -> RandomizedSimulation:
        assert crops.shape == (config.batch_size, config.crop_length)
        assert rate == 8
        return RandomizedSimulation(
            clean, noisy, np.zeros_like(noisy), np.zeros(2),
            np.zeros_like(noisy, dtype=bool),
        )

    loss = sequence.demeaned_mse

    def check_target(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        torch.testing.assert_close(target, torch.from_numpy(clean_scaled))
        losses.append(prediction.detach())
        return loss(prediction, target)

    monkeypatch.setattr(sequence_batches, "simulate_randomized", simulate)
    monkeypatch.setattr(sequence, "demeaned_mse", check_target)
    subjects = np.array([2, 5, 10])
    background = BackgroundSignals(time, np.vstack((clean, clean[0])), subjects)
    split = split_signals(subjects, 0.34, 0.33, seed=42)
    sequence.train(
        background, split, config, Probe, {}, tmp_path / "model.pt", input_mode=mode
    )
    assert len(losses) == 2
    torch.testing.assert_close(losses[0], torch.from_numpy(primary_scaled) * 0.5)


@pytest.mark.parametrize("mode", ["tddr-first", "tddr-input"])
@pytest.mark.parametrize("window_length", [None, 32])
def test_inference_uses_whole_signal_tddr_and_matched_subtraction(
    mode: SequenceInputMode, window_length: int | None,
) -> None:
    class ConstantArtifact(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[np.ndarray] = []

        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            self.seen.append(inputs.numpy())
            primary = inputs if inputs.ndim == 2 else inputs[:, 0]
            artifact = torch.full_like(primary, 0.375)
            return artifact if return_artifact else primary - artifact

    scale = 1e-4
    time = np.arange(70)[None] / 8
    noisy = 40e-6 * np.sin(time) + 450e-6 * (time > 4)
    corrected = tddr_batch(noisy, 8)
    primary = corrected if mode == "tddr-first" else noisy
    model = ConstantArtifact()
    denoiser = LoadedSequenceDenoiser(
        model, scale, 8, torch.device("cpu"), None,
        input_mode=mode, window_length=window_length,
    )
    actual = denoiser.denoise(noisy, 8)
    np.testing.assert_allclose(actual, primary - 0.375 * scale, rtol=0, atol=3e-11)

    windows = (
        [slice(None)] if window_length is None
        else [slice(start, start + window_length) for start in (0, 16, 32, 38)]
    )
    for inputs, window in zip(model.seen, windows, strict=True):
        expected, _ = center_and_scale(primary[:, window], scale)
        if mode == "tddr-input":
            auxiliary, _ = center_and_scale(corrected[:, window], scale)
            expected = np.stack((expected, auxiliary), axis=1)
        np.testing.assert_array_equal(inputs, expected)


def test_tddr_input_modes_require_tddr_minimum_samples() -> None:
    from evaluation.sequence import LoadedSequenceDenoiser
    from methods.tddr.batch import MINIMUM_SAMPLES

    def denoiser(mode: str) -> LoadedSequenceDenoiser:
        denoiser = LoadedSequenceDenoiser.__new__(LoadedSequenceDenoiser)
        denoiser.input_mode = mode
        return denoiser

    assert denoiser("noisy").minimum_samples(8.0) == 1
    for mode in ("tddr-first", "tddr-input"):
        assert denoiser(mode).minimum_samples(8.0) == MINIMUM_SAMPLES == 13
