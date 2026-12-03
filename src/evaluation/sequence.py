"""Restore sequence checkpoints and denoise rows of HbO."""

from __future__ import annotations

from collections.abc import Callable
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from config import InferenceConfig
from evaluation.sequence_postprocessing import postprocess_output
from evaluation.streaming import StreamingConfig, stream_signal
from methods.base import Denoiser
from methods.sequence_inputs import (
    SequenceInputMode,
    input_signals,
    scale_inputs,
)
from training.device import select_device
from training.normalization import center_and_scale

# Random channel groupings averaged per run by multichannel models.
CHANNEL_GROUP_REPEATS = 4

if TYPE_CHECKING:
    from training.sequence import SequenceCheckpoint


def _blend_artifacts(
    shape: tuple[int, ...],
    length: int,
    predict: Callable[[slice], np.ndarray],
) -> np.ndarray:
    """Align artifact offsets and cross-fade overlapping windows."""
    last = shape[-1] - length
    starts = list(range(0, last + 1, max(1, length // 2)))
    if starts[-1] != last:
        starts.append(last)

    blended = np.empty(shape, dtype=np.float64)
    end = 0
    for start in starts:
        window = slice(start, start + length)
        artifact = predict(window).astype(np.float64)
        overlap = end - start
        if overlap > 0:
            previous = blended[..., start:end]
            artifact += (
                previous.mean(axis=-1, keepdims=True)
                - artifact[..., :overlap].mean(axis=-1, keepdims=True)
            )
            fade_in = np.linspace(0, 1, overlap)
            artifact[..., :overlap] = previous + fade_in * (
                artifact[..., :overlap] - previous
            )
        blended[..., window] = artifact
        end = start + length
    return blended


class LoadedSequenceDenoiser(Denoiser):
    """Denoise signals in one pass or in overlapping training-size windows."""

    stream: StreamingConfig | None = None

    def __init__(
        self,
        model: nn.Module,
        scale: float,
        sampling_rate_hz: float,
        device: torch.device,
        train_subjects: tuple[int, ...] | None,
        *,
        input_mode: SequenceInputMode = "noisy",
        window_length: int | None = None,
        channel_group: int | None = None,
        output_low_pass_hz: float | None = None,
        motion_gate: float | None = None,
    ) -> None:
        for name, value in (
            ("output_low_pass_hz", output_low_pass_hz),
            ("motion_gate", motion_gate),
        ):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive.")
        self.model = model.eval()
        self.scale = scale
        self.sampling_rate_hz = sampling_rate_hz
        self.device = str(device)
        self._device = device
        self.train_subjects = train_subjects
        self.input_mode = input_mode
        self.window_length = window_length
        # Multichannel models see this many channels at once, as in training.
        self.channel_group = channel_group
        self.output_low_pass_hz = output_low_pass_hz
        self.motion_gate = motion_gate

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        return isclose(sampling_rate_hz, self.sampling_rate_hz)

    def enable_streaming(self, config: StreamingConfig) -> None:
        """Select block inference for a windowed per-channel checkpoint."""
        if self.channel_group is not None:
            raise ValueError(
                "Live evaluation does not support channel groups."
            )
        if self.window_length is None or self.window_length < 1:
            raise ValueError("Live evaluation requires a model window length.")
        self.stream = config

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        # Live TDDR passes through prefixes that are too short for its filter.
        if self.stream is not None or self.input_mode in ("noisy", "hbo-hbr"):
            return 1
        from methods.tddr.batch import MINIMUM_SAMPLES

        return MINIMUM_SAMPLES

    def _windowed_artifact(
        self, primary: np.ndarray, auxiliary: np.ndarray | None, length: int
    ) -> np.ndarray:
        """Blend artifact estimates in the network's scaled units."""
        def predict(window: slice) -> np.ndarray:
            other = None if auxiliary is None else auxiliary[:, window]
            inputs, _ = scale_inputs(primary[:, window], other, self.scale)
            prediction = self.model(
                torch.from_numpy(inputs).to(self._device), return_artifact=True
            )
            return prediction[0].cpu().numpy()

        return _blend_artifacts(primary.shape[-1:], length, predict)

    def _check_rate(self, sampling_rate_hz: float) -> None:
        if not self.supports_sampling_rate(sampling_rate_hz):
            raise ValueError(
                f"The checkpoint expects {self.sampling_rate_hz:g} Hz, "
                f"but the signals are sampled at {sampling_rate_hz:g} Hz."
            )

    def _postprocess(
        self, signals: np.ndarray, output: np.ndarray, sampling_rate_hz: float
    ) -> np.ndarray:
        return postprocess_output(
            signals, output, sampling_rate_hz,
            output_low_pass_hz=self.output_low_pass_hz,
            motion_gate=self.motion_gate,
        )

    def _denoise_streaming(
        self, signals: np.ndarray, sampling_rate_hz: float,
    ) -> np.ndarray:
        assert self.stream is not None and self.window_length is not None

        def predict(inputs: np.ndarray) -> np.ndarray:
            tensor = torch.from_numpy(inputs).to(self._device)
            return self.model(tensor, return_artifact=True).cpu().numpy()

        return stream_signal(
            signals, predict, self.stream, sampling_rate_hz,
            window_length=self.window_length, scale=self.scale,
            input_mode=self.input_mode,
            output_low_pass_hz=self.output_low_pass_hz,
            motion_gate=self.motion_gate,
        )

    def _denoise_row(
        self, row: np.ndarray, sampling_rate_hz: float,
    ) -> np.ndarray:
        primary, auxiliary = input_signals(
            row[np.newaxis], sampling_rate_hz, self.input_mode
        )
        length = self.window_length
        if length is not None and row.size > length:
            artifact = self._windowed_artifact(primary, auxiliary, length)
            scaled, mean = center_and_scale(primary, self.scale)
            # Match the network's float32 subtraction for whole signals.
            normalized = scaled[0] - artifact.astype(scaled.dtype)
        else:
            scaled, mean = scale_inputs(primary, auxiliary, self.scale)
            inputs = torch.from_numpy(scaled).to(self._device)
            normalized = self.model(inputs)[0].cpu().numpy()
        output = normalized.astype(np.float64) * self.scale + mean[0]
        # Gate the whole correction, including TDDR's in tddr-first mode.
        return self._postprocess(row, output, sampling_rate_hz)

    @torch.no_grad()
    def denoise(
        self,
        signals: np.ndarray,
        sampling_rate_hz: float,
        *,
        signal_seconds: list[float] | None = None,
    ) -> np.ndarray:
        if self.input_mode == "hbo-hbr":
            raise ValueError(
                "This method requires HbO and HbR. Use benchmark_v3 or denoise_run."
            )
        self._check_rate(sampling_rate_hz)
        if signals.ndim != 2 or not signals.shape[1]:
            raise ValueError("Expected rows with at least one sample each.")

        denoised = np.empty(signals.shape, dtype=np.float64)
        for index, row in enumerate(signals):
            start = perf_counter()
            if self.stream is not None:
                denoised[index] = self._denoise_streaming(
                    row, sampling_rate_hz
                )
            else:
                denoised[index] = self._denoise_row(row, sampling_rate_hz)
            if signal_seconds is not None:
                signal_seconds.append(perf_counter() - start)
        return denoised

    @torch.no_grad()
    def denoise_run(
        self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
        sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        wavelengths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self.input_mode != "hbo-hbr":
            return super().denoise_run(
                hbo, hbr, channel_labels, sampling_rate_hz,
                signal_seconds=signal_seconds,
            )
        self._check_rate(sampling_rate_hz)
        if hbo.ndim != 2 or hbo.shape != hbr.shape or not all(hbo.shape):
            raise ValueError("Expected matching HbO and HbR rows with samples.")
        signals = np.stack((hbo, hbr), axis=1)
        output = np.empty_like(signals, dtype=np.float64)
        if self.channel_group is not None:
            start = perf_counter()
            output = self._denoise_channel_groups(signals, self.channel_group)
            output = self._postprocess(signals, output, sampling_rate_hz)
            if signal_seconds is not None:
                # Report per channel, like the per-row path.
                elapsed = perf_counter() - start
                signal_seconds.extend([elapsed / len(signals)] * len(signals))
            return output[:, 0], output[:, 1]
        for row in range(len(signals)):
            start = perf_counter()
            if self.stream is not None:
                output[row] = self._denoise_streaming(
                    signals[row], sampling_rate_hz
                )
            else:
                prediction = self._denoise_chromophores(signals[row])
                output[row] = self._postprocess(
                    signals[row], prediction, sampling_rate_hz
                )
            if signal_seconds is not None:
                signal_seconds.append(perf_counter() - start)
        return output[:, 0], output[:, 1]

    def _denoise_channel_groups(self, signals: np.ndarray, size: int) -> np.ndarray:
        """Average random groups of exactly `size` channels, the training set size."""
        channels = len(signals)
        if channels <= size:
            return self._denoise_chromophores(signals)
        rng = np.random.default_rng(0)
        total = np.zeros(signals.shape, dtype=np.float64)
        counts = np.zeros(channels)
        for _ in range(CHANNEL_GROUP_REPEATS):
            order = rng.permutation(channels)
            for start in range(0, channels, size):
                members = order[start:start + size]
                # Fill a short last group with channels already covered.
                fill = rng.choice(order[:start], size - len(members), replace=False)
                group = np.r_[members, fill]
                total[members] += self._denoise_chromophores(signals[group])[:len(members)]
                counts[members] += 1
        return total / counts[:, None, None]

    def _denoise_chromophores(self, signals: np.ndarray) -> np.ndarray:
        length = self.window_length
        scaled, mean = center_and_scale(signals, self.scale)
        if length is not None and signals.shape[-1] > length:
            def predict(window: slice) -> np.ndarray:
                inputs, _ = center_and_scale(signals[..., window], self.scale)
                tensor = torch.from_numpy(inputs[None]).to(self._device)
                return self.model(tensor, return_artifact=True)[0].cpu().numpy()

            artifact = _blend_artifacts(signals.shape, length, predict)
            normalized = scaled - artifact.astype(scaled.dtype)
        else:
            tensor = torch.from_numpy(scaled[None]).to(self._device)
            normalized = self.model(tensor)[0].cpu().numpy()
        return normalized.astype(np.float64) * self.scale + mean


def load_denoiser(
    path: Path,
    version: str,
    model_factory: Callable[..., nn.Module],
    config: InferenceConfig,
    *,
    input_mode: SequenceInputMode = "noisy",
    windowed_inference: bool = False,
    channel_group: int | None = None,
    output_low_pass_hz: float | None = None,
    motion_gate: float | None = None,
) -> Denoiser:
    """Restore the saved architecture, trained weights, and signal scaling."""
    device = select_device(config.device)
    checkpoint: SequenceCheckpoint = torch.load(
        path, map_location=device, weights_only=True
    )
    saved_mode = checkpoint.get("input_mode", "noisy")
    if saved_mode != input_mode:
        raise ValueError(
            f"Checkpoint at {path} has input mode {saved_mode!r}. "
            f"Expected {input_mode!r}."
        )
    rate = checkpoint.get("sampling_rate_hz")
    if rate is None or not isfinite(rate) or rate <= 0:
        raise ValueError(
            f"Checkpoint at {path} is missing a valid sampling rate. "
            f"Please retrain with `uv run main.py train {version}`."
        )
    scale = checkpoint["scale"]
    if not isfinite(scale) or scale <= 0:
        raise ValueError(f"Checkpoint at {path} has an invalid scale.")
    window_length = None
    if windowed_inference:
        window_length = checkpoint.get("crop_length")
        if not isinstance(window_length, int) or window_length < 1:
            raise ValueError(f"Checkpoint at {path} has an invalid crop length.")
    model = model_factory(**checkpoint["model_settings"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    subjects = checkpoint.get("train_subjects")
    train_subjects = None if subjects is None else tuple(subjects)
    loaded = LoadedSequenceDenoiser(
        model, scale, rate, device, train_subjects,
        input_mode=input_mode, window_length=window_length, channel_group=channel_group,
        output_low_pass_hz=output_low_pass_hz, motion_gate=motion_gate,
    )
    if (datasets := checkpoint.get("train_subjects_by_dataset")) is not None:
        loaded.train_subjects_by_dataset = {
            name: tuple(subjects) for name, subjects in datasets.items()
        }
    return loaded
