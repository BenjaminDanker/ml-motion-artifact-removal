from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
from scipy.signal import butter, sosfiltfilt
from torch import nn

from evaluation.sequence import LoadedSequenceDenoiser
from evaluation.sequence_postprocessing import postprocess_output
from methods.base import Version
from methods.sequence import SequenceVersion


def test_output_low_pass_suppresses_added_high_frequency() -> None:
    rate = 8
    time = np.arange(160 * rate) / rate
    slow = np.sin(2 * np.pi * 0.05 * time)
    fast = np.sin(2 * np.pi * 1.5 * time)

    class AddSinusoid(nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs + inputs.new_tensor(fast)

    model = AddSinusoid()
    device = torch.device("cpu")
    baseline = LoadedSequenceDenoiser(model, 1, rate, device, None)
    np.testing.assert_allclose(
        baseline.denoise(slow[None], rate)[0], slow + fast, atol=1e-7
    )

    filtered = LoadedSequenceDenoiser(
        model, 1, rate, device, None, output_low_pass_hz=0.5,
    ).denoise(slow[None], rate)[0]
    interior = slice(10 * rate, -10 * rate)
    np.testing.assert_allclose(filtered[interior], slow[interior], atol=0.002)


def test_output_low_pass_handles_short_rows_and_skips_at_nyquist() -> None:
    output = np.array([1., 2., 1.])
    settings = {"output_low_pass_hz": 0.5, "motion_gate": None}
    np.testing.assert_array_equal(
        postprocess_output(output, output, 1, **settings), output
    )
    sos = butter(3, 0.5, fs=8, output="sos")
    np.testing.assert_array_equal(
        postprocess_output(output, output, 8, **settings),
        sosfiltfilt(sos, output, padlen=2),
    )


def test_gate_preserves_identity_and_rows_without_derivative_scale() -> None:
    signal = np.array([0., 1., 4., 2., 3.])
    settings = {"output_low_pass_hz": None, "motion_gate": 1.0}
    np.testing.assert_array_equal(
        postprocess_output(signal, signal, 8, **settings), signal
    )
    for signal in (np.arange(5.), np.array([3.])):
        output = signal + 1
        np.testing.assert_array_equal(
            postprocess_output(signal, output, 8, **settings), output
        )


def test_gate_keeps_large_step_correction_and_discards_wiggles() -> None:
    clean = np.r_[0., np.cumsum(np.tile([-2., -1., 1., 2.], 100))]
    # Increasing one of the largest derivatives preserves the median and MAD.
    sigma = 1.4826 * 1.5
    noisy = clean.copy()
    noisy[200:] += 50 * sigma
    artifact = noisy - clean
    artifact[20:100:2] += 0.5 * sigma
    artifact[300:380:2] += 0.5 * sigma

    corrected = postprocess_output(
        noisy, noisy - artifact, 8, output_low_pass_hz=None, motion_gate=1.0,
    )
    np.testing.assert_array_equal(corrected, clean)


@pytest.mark.parametrize("channel_group", [None, 2])
def test_run_filters_then_gates_each_chromophore_after_windowing(
    channel_group: int | None,
) -> None:
    class ScaledArtifact(nn.Module):
        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            artifact = inputs * 0.75
            return artifact if return_artifact else inputs - artifact

    hbo, hbr = np.random.default_rng(3).normal(size=(2, 3, 160))
    hbo[:, 40:] += 100
    hbr[:, 120:] -= 100
    hbr[1] = np.arange(hbr.shape[-1])
    inputs = (hbo, hbr, np.arange(len(hbo)), 8)
    device = torch.device("cpu")
    make_denoiser = partial(
        LoadedSequenceDenoiser, ScaledArtifact(), 1, 8, device, None,
        input_mode="hbo-hbr", window_length=64, channel_group=channel_group,
    )
    raw = make_denoiser().denoise_run(*inputs)
    processed = make_denoiser(
        output_low_pass_hz=0.5, motion_gate=1.0
    ).denoise_run(*inputs)
    sos = butter(3, 0.5, fs=8, output="sos")
    for signals, before, after in zip((hbo, hbr), raw, processed, strict=True):
        assert before is not None and after is not None
        for signal, output, actual in zip(signals, before, after, strict=True):
            expected = postprocess_output(
                signal, sosfiltfilt(sos, output), 8,
                output_low_pass_hz=None, motion_gate=1.0,
            )
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("name", "source", "size"), [
    ("unet_v12_gated", "unet_v9_long-cosine", {"widths": (8, 16)}),
    ("unet_v13_hbo-hbr-gated", "unet_v10_hbo-hbr-long", {"widths": (8, 16)}),
    ("unet_v15_hbo-hbr-broad-gated", "unet_v14_hbo-hbr-broad", {"widths": (8, 16)}),
    ("unet_v17_hbo-hbr-dense-gated", "unet_v16_hbo-hbr-dense", {"widths": (8, 16)}),
    (
        "unet_v19_hbo-hbr-dense-transformer-gated",
        "unet_v18_hbo-hbr-dense-transformer",
        {"widths": (8, 16)},
    ),
    (
        "mcunet_v3_channel-attention-dense-gated", "mcunet_v2_channel-attention-dense",
        {"widths": (8, 16)},
    ),
    ("transformer_v2_patch-encoder-gated", "transformer_v1_patch-encoder", {}),
    ("lstm_v10_gated", "lstm_v8_long-cosine", {"hidden_size": 4}),
])
def test_gated_version_loads_its_source_checkpoint(
    version_at: Callable[[str], Version], name: str, source: str,
    size: dict[str, int | tuple[int, ...]],
) -> None:
    version, original = version_at(name), version_at(source)
    assert isinstance(version, SequenceVersion)
    assert isinstance(original, SequenceVersion)
    assert version == replace(
        original, name=name, training=None, checkpoint_source=source,
        output_low_pass_hz=0.5, motion_gate=1.0,
    )
    assert version.checkpoint_file == original.checkpoint_file
    factory, settings = original.model_spec()
    settings |= size
    state = factory(**settings).state_dict()
    original.results_dir.mkdir(parents=True)
    torch.save({
        "model_state": state, "model_settings": settings, "scale": 1.0,
        "sampling_rate_hz": 8, "input_mode": original.input_mode,
        "crop_length": 64,
    }, original.checkpoint_file)

    loaded = version.load(replace(version.evaluation, device="cpu"))
    assert isinstance(loaded, LoadedSequenceDenoiser)
    assert loaded.input_mode == original.input_mode
    assert loaded.channel_group == original.channels_per_crop
    window_length = 64 if original.windowed_inference else None
    assert loaded.window_length == window_length
    assert loaded.output_low_pass_hz == 0.5
    assert loaded.motion_gate == 1.0
    for key, parameter in loaded.model.state_dict().items():
        torch.testing.assert_close(parameter, state[key], rtol=0, atol=0)
