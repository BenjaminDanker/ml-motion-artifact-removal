import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import main as cli
from benchmark.settings import BENCHMARK_V3
from benchmark.simulated import SimulatedBenchmark
from evaluation.sequence import LoadedSequenceDenoiser
from evaluation.sequence_postprocessing import postprocess_output
from evaluation.streaming import StreamingConfig
from methods.base import Version
from methods.registry import REGISTRY
from methods.sequence_inputs import SequenceInputMode
from pipelines import compare_evaluations, evaluate_denoiser
from training.normalization import center_and_scale

RATE = 8


class WindowArtifact(nn.Module):
    def __init__(self, *, tddr_input: bool = False) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []
        self.tddr_input = tddr_input

    def forward(
        self, inputs: torch.Tensor, *, return_artifact: bool = False,
    ) -> torch.Tensor:
        self.batch_sizes.append(len(inputs))
        source = inputs[:, 1] if self.tddr_input else inputs
        primary = inputs[:, 0] if self.tddr_input else inputs
        artifact = 0.5 * source + 0.25 * source[..., -1:]
        return artifact if return_artifact else primary - artifact


def _predict(
    method: LoadedSequenceDenoiser, signals: np.ndarray,
) -> np.ndarray:
    if method.input_mode != "hbo-hbr":
        return method.denoise(signals, RATE)
    hbo, hbr = method.denoise_run(
        signals[:1], signals[1:], np.array([0]), RATE
    )
    assert hbr is not None
    return np.concatenate((hbo, hbr))


@pytest.mark.parametrize("mode", ["noisy", "hbo-hbr"])
@pytest.mark.parametrize("samples", [1, 18])
def test_single_streaming_block_matches_one_window(
    mode: SequenceInputMode, samples: int,
) -> None:
    model = WindowArtifact()
    scale = 0.3
    signals = np.random.default_rng(9).normal(size=(2, samples))
    if mode == "noisy":
        signals = signals[:1]
    inputs, _ = center_and_scale(signals, scale)
    tensor = torch.from_numpy(inputs if mode == "noisy" else inputs[None])
    expected = model(tensor, return_artifact=True).numpy().astype(np.float64)
    expected = expected.reshape(signals.shape) * scale
    method = LoadedSequenceDenoiser(
        model, scale, RATE, torch.device("cpu"), None,
        input_mode=mode, window_length=samples,
    )
    method.enable_streaming(StreamingConfig(samples / RATE, samples / RATE))
    live = _predict(method, signals)
    np.testing.assert_allclose(
        signals - live, expected, rtol=0, atol=1e-15
    )
    assert model.batch_sizes == [1, 1]


def test_streaming_trims_padding_and_aligns_artifact_offsets() -> None:
    class FixedWindows(nn.Module):
        def forward(
            self, inputs: torch.Tensor, *, return_artifact: bool = False,
        ) -> torch.Tensor:
            assert return_artifact
            padded = np.array([0, 0, 1, 2])
            np.testing.assert_array_equal(inputs[0], padded - padded.mean())
            return inputs.new_tensor([
                [90, 1, 2, 3], [10, 20, 30, 40], [20, 21, 22, 23],
                [20, 21, 22, 23],
            ])

    method = LoadedSequenceDenoiser(
        FixedWindows(), 1, RATE, torch.device("cpu"), None, window_length=4,
    )
    method.enable_streaming(StreamingConfig(1 / RATE, 2 / RATE))
    signals = np.arange(7, dtype=float)[None]
    output = method.denoise(signals, RATE)
    np.testing.assert_array_equal(
        signals - output, [[1, 2, 12, 22, 23, 24, 25]]
    )


def test_streaming_batches_windows_in_groups_of_64() -> None:
    model = WindowArtifact()
    method = LoadedSequenceDenoiser(
        model, 1, RATE, torch.device("cpu"), None, window_length=12,
    )
    method.enable_streaming(StreamingConfig(0, 1 / RATE))
    method.denoise(np.arange(131, dtype=float)[None], RATE)
    assert model.batch_sizes == [64, 64, 3]


def test_streaming_rejects_a_block_outside_its_model_window() -> None:
    model = WindowArtifact()
    method = LoadedSequenceDenoiser(
        model, 1, RATE, torch.device("cpu"), None, window_length=8,
    )
    method.enable_streaming(StreamingConfig(1 / RATE))
    with pytest.raises(ValueError, match="outside the model window"):
        method.denoise(np.arange(9, dtype=float)[None], RATE)
    assert model.batch_sizes == []


@pytest.mark.parametrize("mode", [
    "noisy", "hbo-hbr", "tddr-first", "tddr-input",
])
@pytest.mark.parametrize("gated", [False, True])
def test_streaming_blocks_only_use_input_up_to_their_lookahead(
    mode: SequenceInputMode, gated: bool,
) -> None:
    rng = np.random.default_rng(17)
    signals = rng.normal(size=(2 if mode == "hbo-hbr" else 1, 71))
    signals[:, 12:] += 30
    method = LoadedSequenceDenoiser(
        WindowArtifact(tddr_input=mode == "tddr-input"),
        1, RATE, torch.device("cpu"), None, input_mode=mode, window_length=32,
        output_low_pass_hz=0.5 if gated else None,
        motion_gate=1.0 if gated else None,
    )
    method.enable_streaming(StreamingConfig(5 / RATE, 6 / RATE))
    original = _predict(method, signals)
    for end in (6, 18, 60):
        cutoff = end + 5
        changed = signals.copy()
        changed[:, cutoff:] += 60 * rng.normal(size=changed[:, cutoff:].shape)
        after = _predict(method, changed)
        np.testing.assert_array_equal(original[:, :end], after[:, :end])
        assert not np.allclose(original[:, end:], after[:, end:])


@pytest.mark.parametrize(("low_pass", "gate"), [
    (0.5, 1.0), (None, 1.0), (0.5, None),
])
def test_streaming_postprocessing_matches_offline_with_full_lookahead(
    low_pass: float | None, gate: float | None,
) -> None:
    signals = np.random.default_rng(12).normal(size=(2, 83))
    signals[0, 28:] += 50
    signals[1] = np.arange(signals.shape[-1])
    config = StreamingConfig(20, 0.5)
    methods = [
        LoadedSequenceDenoiser(
            WindowArtifact(), 1, RATE, torch.device("cpu"), None,
            input_mode="hbo-hbr", window_length=128,
            output_low_pass_hz=cutoff, motion_gate=threshold,
        )
        for cutoff, threshold in ((None, None), (low_pass, gate))
    ]
    for method in methods:
        method.enable_streaming(config)
    raw, gated = methods
    expected = postprocess_output(
        signals, _predict(raw, signals), RATE,
        output_low_pass_hz=low_pass, motion_gate=gate,
    )
    np.testing.assert_allclose(
        _predict(gated, signals), expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(("version", "error"), [
    ("none_v1", "only supported for sequence versions"),
    ("mcunet_v1", "does not support channel groups"),
    ("lstm_v10", "requires a model window length"),
])
def test_live_cli_rejects_unsupported_versions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    version: str, error: str,
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["main.py", "evaluate", version, "--lookahead", "0"],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize(("hop_option", "suffix", "hop"), [
    ([], "", 1.0),
    (["--hop", "1.0"], "", 1.0),
    (["--hop", "0.5"], "_hop0.5", 0.5),
])
def test_live_cli_report_names_and_contents(
    monkeypatch: pytest.MonkeyPatch, version_at: Callable[[str], Version],
    hop_option: list[str], suffix: str, hop: float,
) -> None:
    version = version_at("unet_v4")
    model = WindowArtifact()
    method = LoadedSequenceDenoiser(
        model, 1, BENCHMARK_V3.sampling_rate_hz, torch.device("cpu"), None,
        window_length=64,
    )
    time = np.arange(32) / BENCHMARK_V3.sampling_rate_hz
    signals = np.sin(time[None])
    simulated = SimulatedBenchmark(
        clean_signals=signals, noisy_signals=signals, hrf_regressors=signals,
        hrf_amplitudes=np.zeros(1),
        artifact_event_mask=np.zeros_like(signals, dtype=bool), time=time,
        subject_numbers=np.array([171]), run_numbers=np.array([1]),
    )
    monkeypatch.setattr(REGISTRY, "lookup", lambda name: version)
    monkeypatch.setattr(evaluate_denoiser, "_load_method", lambda *_: method)
    monkeypatch.setattr(
        evaluate_denoiser, "load_simulated_benchmark",
        lambda *_: (simulated, Path("simulated-test.npz")),
    )
    monkeypatch.setattr(evaluate_denoiser, "find_motion_runs", lambda *_: [])
    monkeypatch.setattr(
        evaluate_denoiser, "real_motion_metrics", lambda *_: {},
    )
    monkeypatch.setattr(
        evaluate_denoiser, "simulated_group_metrics", lambda *_: {},
    )
    monkeypatch.setattr(sys, "argv", [
        "main.py", "evaluate", version.name, "--benchmark", "benchmark_v3",
        "--lookahead", "2.5", *hop_option,
    ])

    cli.main()

    assert method.stream == StreamingConfig(2.5, hop)
    assert len(model.batch_sizes) == 1 and model.batch_sizes[0] > 1
    filename = f"evaluation_benchmark_v3_lookahead2.5{suffix}.json"
    assert [path.name for path in version.results_dir.iterdir()] == [filename]
    report = json.loads((version.results_dir / filename).read_text())
    assert report["lookahead_seconds"] == 2.5
    assert report["hop_seconds"] == hop
    assert not version.processed_dir.exists()
    with pytest.raises(
        FileNotFoundError, match="No benchmark_v3 evaluation reports"
    ):
        compare_evaluations.main(results_root=version.results_dir.parent)
