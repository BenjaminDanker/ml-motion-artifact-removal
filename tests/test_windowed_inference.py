import numpy as np
import pytest
import torch
from torch import nn

from evaluation.sequence import LoadedSequenceDenoiser


def _denoiser(
    model: nn.Module, window_length: int | None = None,
) -> LoadedSequenceDenoiser:
    return LoadedSequenceDenoiser(
        model, 1, 8, torch.device("cpu"), None, window_length=window_length
    )


def test_windowed_inference_centers_windows_and_aligns_artifact_offsets() -> None:
    class Offset(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.windows: list[torch.Tensor] = []

        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            assert return_artifact
            self.windows.append(inputs)
            return inputs + 2 * len(self.windows)

    model = Offset()
    signals = np.arange(15, dtype=float)[None]
    corrected = _denoiser(model, 8).denoise(signals, 8)
    assert len(model.windows) == 3
    for tensor, start in zip(model.windows, (0, 4, 7), strict=True):
        expected = signals[:, start:start + 8]
        torch.testing.assert_close(
            tensor, torch.tensor(expected - expected.mean(), dtype=torch.float32)
        )
    np.testing.assert_allclose(corrected, np.full_like(signals, 1.5))


def test_windowed_inference_cross_fades_the_already_blended_overlap() -> None:
    class FixedWindows(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.artifacts = iter([
                [0, 0, 0, 0], [10, 12, 14, 16], [20, 19, 20, 21],
            ])

        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            assert return_artifact
            return inputs.new_tensor([next(self.artifacts)])

    signals = np.arange(7, dtype=float)[None]
    actual = _denoiser(FixedWindows(), 4).denoise(signals, 8)
    expected_artifact = np.array([[0, 0, 0, 1, 8 / 3, 10 / 3, 13 / 3]])
    np.testing.assert_allclose(actual, signals - expected_artifact)


@pytest.mark.parametrize("length", [5, 8, 21])
def test_windowed_and_whole_inference_agree_for_a_constant_artifact(
    length: int,
) -> None:
    class Constant(nn.Module):
        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            artifact = torch.full_like(inputs, 0.5)
            return artifact if return_artifact else inputs - artifact

    signals = np.random.default_rng(2).normal(size=(2, length))
    windowed = _denoiser(Constant(), 8).denoise(signals, 8)
    whole = _denoiser(Constant()).denoise(signals, 8)
    np.testing.assert_array_equal(windowed, whole)
    np.testing.assert_allclose(windowed, signals - 0.5, atol=2e-7)


def test_short_signal_uses_the_existing_whole_row_path() -> None:
    class Roll(nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs.roll(1, dims=-1)

    signals = np.random.default_rng(11).normal(size=(2, 7))
    windowed = _denoiser(Roll(), 8).denoise(signals, 8)
    whole = _denoiser(Roll()).denoise(signals, 8)
    np.testing.assert_array_equal(windowed, whole)
