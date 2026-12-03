from collections.abc import Callable, Iterator
from dataclasses import replace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from torch import nn

from evaluation.sequence import LoadedSequenceDenoiser
from methods.base import Version
from methods.registry import REGISTRY
from methods.unet.versions import UNetVersion
from simulation.run import RunSimulation, RunSimulationConfig
from training import chromophores
from training.background import RaggedBackground
from training.crops import BalancedCropSampler, BalancedRunCropSampler
from training.schedules import warmup_cosine_rate
from training.sequence import chromophore_mse
from training.splits import SignalSplit


@pytest.fixture(autouse=True)
def single_torch_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_broad_unet_uses_the_preset_on_training_and_validation_crops(
    version_at: Callable[[str], Version], monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = version_at("unet_v14")
    assert isinstance(version, UNetVersion) and version.training is not None
    version = replace(
        version, widths=(8, 16), training=replace(
            version.training, batch_size=2, crop_length=64,
            validation_batches=1, device="cpu",
        ),
    )
    subjects = np.arange(1, 4)
    signals = np.repeat(np.tile([0, 1e-5, 2e-5], 2), 64)
    background = RaggedBackground(
        signals, np.arange(7) * 64, np.tile(subjects, 2),
        np.repeat(version.background_datasets, 3), 8, hbr=-signals,
        wavelengths=np.tile([760, 850], (6, 1)),
    )
    split = SignalSplit(
        subjects, np.array([0]), np.array([1]), np.array([2]),
        subjects[:1], subjects[1:2], subjects[2:],
    )
    original = chromophores.simulate_run
    crops = []

    class FirstTrainingCrop(Exception):
        """Stop as soon as the training sampler is used."""

    def capture(
        hbo: np.ndarray, rate: float, rng: np.random.Generator,
        config: RunSimulationConfig, *, background_hbr: np.ndarray,
        wavelengths: tuple[float, float],
    ) -> RunSimulation:
        assert config is version.run_simulation and hbo.shape == (1, 64)
        crops.append(hbo[0, 0])
        if hbo[0, 0] == 0:
            raise FirstTrainingCrop
        return original(
            hbo, rate, rng, config, background_hbr=background_hbr,
            wavelengths=wavelengths,
        )

    monkeypatch.setattr(chromophores, "simulate_run", capture)
    with pytest.raises(FirstTrainingCrop):
        version.train(background, dict.fromkeys(version.background_datasets, split))
    assert crops == [1e-5, 1e-5, 0]


@pytest.mark.parametrize(
    ("bounds", "draws"), [((1.0, 1.0), 0), ((0.5, 5.0), 3)],
)
def test_rate_scale_is_drawn_per_crop_even_at_matching_wavelengths(
    bounds: tuple[float, float], draws: int,
) -> None:
    signals = np.zeros(192)
    background = RaggedBackground(
        signals, np.array([0, 192]), np.array([1]), np.array(["test"]), 8,
        hbr=signals, wavelengths=np.array([[760, 850]]),
    )
    sampler = Mock(spec=BalancedCropSampler)
    sampler.sample_indices.return_value = (
        np.zeros(3, int), np.arange(192).reshape(3, 64),
    )
    config = RunSimulationConfig(
        chromophore_artifacts=True, artifact_rate_scale_range=bounds,
    )
    rng = Mock(wraps=np.random.default_rng(3))
    chromophores.chromophore_batch(background, sampler, 3, 1.0, config, rng)
    assert rng.uniform.call_args_list.count(call(*np.log(bounds))) == draws
    rng.spawn.assert_not_called()


@pytest.mark.parametrize(
    ("name", "size"),
    [("lstm_v7", {"hidden_size": 4}), ("unet_v7", {"widths": (8, 16, 24, 32)})],
)
def test_two_chromophore_models_predict_residuals(
    name: str, size: dict[str, int | tuple[int, ...]],
) -> None:
    factory, settings = REGISTRY.lookup(name).model_spec()
    model = factory(**(settings | size))
    inputs = torch.randn(3, 2, 37)
    outputs = model(inputs)
    assert outputs.shape == inputs.shape
    torch.testing.assert_close(outputs, inputs - model(inputs, return_artifact=True))

    demeaned = torch.tensor([-1.0, 0.0, 1.0])
    # The two chromophores have offsets and different squared errors.
    errors = torch.stack((demeaned + 3, 2 * demeaned - 5))[None]
    loss = chromophore_mse(errors, torch.zeros_like(errors))
    assert loss.item() == pytest.approx(10 / 3)


def test_multichannel_windowed_inference_uses_every_channel_and_returns_hbr() -> None:
    class FixedArtifact(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.windows = 0

        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            assert return_artifact and inputs.shape == (1, 5, 2, 8)
            torch.testing.assert_close(inputs.mean(dim=-1), torch.zeros(1, 5, 2))
            self.windows += 1
            hbo = torch.ones_like(inputs[:, :, 0]) * self.windows
            hbr = torch.ones_like(hbo) * (2 - self.windows * 3)
            return torch.stack((hbo, hbr), dim=-2)

    rng = np.random.default_rng(24)
    hbo, hbr = rng.normal(size=(2, 5, 19))
    model = FixedArtifact()
    denoiser = LoadedSequenceDenoiser(
        model, 1, 8, torch.device("cpu"), None,
        input_mode="hbo-hbr", window_length=8, channel_group=5,
    )
    corrected_hbo, corrected_hbr = denoiser.denoise_run(hbo, hbr, np.arange(5), 8)
    assert model.windows == 4
    np.testing.assert_allclose(corrected_hbo, hbo - 1, atol=3e-7)
    np.testing.assert_allclose(corrected_hbr, hbr + 1, atol=3e-7)


@pytest.mark.parametrize("channels", [1, 3, 17])
def test_channel_attention_is_permutation_equivariant(channels: int) -> None:
    factory, _ = REGISTRY.lookup("mcunet_v1").model_spec()
    model = factory(widths=(8, 16, 24, 32)).eval()
    inputs = torch.randn(2, channels, 2, 41)
    order = torch.arange(channels - 1, -1, -1)
    with torch.no_grad():
        expected = model(inputs)
        assert expected.shape == inputs.shape
        torch.testing.assert_close(model(inputs[:, order]), expected[:, order])
        torch.testing.assert_close(model(inputs[:1]), expected[:1])
        torch.testing.assert_close(model(inputs[0]), expected[0])
        if channels > 1:
            # Perturb other channels at fixed times and check the first changes.
            changed = inputs.clone()
            changed[:, 1:, :, 12:20] += 3
            assert not torch.allclose(model(changed)[:, 0], expected[:, 0])


def test_run_sampler_draws_distinct_channels_from_one_run_and_one_time_span() -> None:
    # Two fit runs for subject 1, one short-channel run for subject 2.
    counts = [25, 19, 15, 20]
    runs = np.repeat([1, 2, 1, 2], counts)
    subjects = np.repeat([1, 1, 2, 2], counts)
    rows = np.arange(len(runs))
    lengths = np.repeat([32, 35, 31, 36], counts)
    offsets = np.r_[0, np.cumsum(lengths)]
    values = np.concatenate([
        100 * row + np.arange(length) for row, length in zip(rows, lengths, strict=True)
    ])
    background = RaggedBackground(
        values, offsets, subjects, np.full(len(rows), "test"), 8, run_numbers=runs,
    )
    empty = rows[:0]
    split = SignalSplit(subjects, rows, empty, empty, np.array([1, 2]), empty, empty)
    sampler = BalancedRunCropSampler(background, {"test": split}, "train", 16, 16)
    chosen, indices = sampler.sample_indices(400, np.random.default_rng(42))
    crops = background.signals[indices]
    assert sampler.skipped_runs == {"test": 1}
    assert crops.shape == (400, 16, 16)
    assert (np.ptp(crops % 100, axis=1) == 0).all()
    assert (np.diff(crops, axis=-1) == 1).all()
    assert (np.ptp(runs[chosen], axis=1) == 0).all()
    assert (np.ptp(subjects[chosen], axis=1) == 0).all()
    assert (np.diff(np.sort(chosen, axis=1), axis=1) > 0).all()
    assert (subjects[chosen[:, 0]] == 1).mean() == pytest.approx(0.5, abs=0.08)
    assert not np.any((subjects[chosen] == 2) & (runs[chosen] == 1))


def test_temporal_transformer_preserves_odd_lengths() -> None:
    factory, _ = REGISTRY.lookup("unet_v8").model_spec()
    model = factory(widths=(8, 16, 24, 32))
    inputs = torch.randn(2, 513)
    assert model(inputs).shape == inputs.shape


def test_long_cosine_schedule_warms_up_and_reaches_its_floor() -> None:
    def rate(step: int) -> float:
        return warmup_cosine_rate(step, 72000, 1000, 1e-3, 1e-5)

    assert rate(1) == pytest.approx(1e-6)
    assert rate(500) == pytest.approx(5e-4)
    assert rate(1000) == pytest.approx(1e-3)
    assert 1e-5 < rate(71999) < rate(36500) < rate(1001) < rate(1000)
    assert rate(36500) == pytest.approx((1e-3 + 1e-5) / 2)
    assert rate(72000) == pytest.approx(1e-5)


def test_channel_groups_match_the_training_set_size() -> None:
    sizes = []

    class GroupSize(torch.nn.Module):
        def forward(self, inputs: torch.Tensor, **_: bool) -> torch.Tensor:
            sizes.append(inputs.shape[1])
            return inputs * 0.5

    hbo, hbr = np.random.default_rng(3).normal(size=(2, 11, 16))
    denoiser = LoadedSequenceDenoiser(
        GroupSize(), 1, 8, torch.device("cpu"), None,
        input_mode="hbo-hbr", channel_group=4,
    )
    corrected_hbo, _ = denoiser.denoise_run(hbo, hbr, np.arange(11), 8)
    # Every group has exactly the training size; every channel is averaged.
    assert set(sizes) == {4} and len(sizes) == 3 * 4
    centred = hbo - hbo.mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(corrected_hbo, hbo - 0.5 * centred, atol=1e-6)
