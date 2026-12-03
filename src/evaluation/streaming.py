"""Denoise sequence blocks using only the input available at emission time."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.signal import butter, sosfiltfilt

from evaluation.sequence_postprocessing import (
    derivative_scale,
    gated_derivative,
)
from methods.sequence_inputs import SequenceInputMode, input_signals
from training.normalization import center_and_scale

BATCH_SIZE = 64
FILTER_HISTORY_SECONDS = 60


@dataclass(frozen=True)
class StreamingConfig:
    """Block timing in seconds for live evaluation."""

    lookahead_seconds: float
    hop_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.lookahead_seconds) or self.lookahead_seconds < 0:
            raise ValueError("--lookahead must be finite and nonnegative.")
        if not isfinite(self.hop_seconds) or self.hop_seconds <= 0:
            raise ValueError("--hop must be finite and positive.")


def _prepare_window(
    signals: np.ndarray, start: int, stop: int, length: int, scale: float,
    sampling_rate_hz: float, input_mode: SequenceInputMode,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the normalized model window and its unpadded primary signal."""
    primary = inputs = signals[..., start:stop]
    if input_mode in ("tddr-first", "tddr-input"):
        # TDDR is zero-phase and must see only the available prefix.
        prepared, auxiliary = input_signals(
            signals[None, :stop], sampling_rate_hz, input_mode
        )
        primary = inputs = prepared[0, start:].copy()
        if auxiliary is not None:
            inputs = np.stack((primary, auxiliary[0, start:]))
    pad = length - (stop - start)
    if pad:
        padding = [(0, 0)] * (inputs.ndim - 1) + [(pad, 0)]
        inputs = np.pad(inputs, padding, mode="edge")
    return center_and_scale(inputs, scale)[0], primary


def _gated_block(
    signals: np.ndarray, filtered: np.ndarray, block: slice, sigma: np.ndarray,
    previous: np.ndarray, sampling_rate_hz: float, motion_gate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the current block's gated steps from the prior correction."""
    derivative = np.diff(signals - filtered, axis=-1)
    retained = gated_derivative(
        derivative, sigma, sampling_rate_hz, motion_gate
    )
    steps = retained[..., max(0, block.start - 1):block.stop - 1]
    correction = previous + np.cumsum(steps, axis=-1)
    if block.start == 0:
        correction = np.concatenate((previous, correction), axis=-1)
    output = np.where(
        sigma == 0, filtered[..., block], signals[..., block] - correction
    )
    return output, correction[..., -1:]


def stream_signal(
    signals: np.ndarray, predict: Callable[[np.ndarray], np.ndarray],
    config: StreamingConfig, sampling_rate_hz: float, *, window_length: int,
    scale: float, input_mode: SequenceInputMode,
    output_low_pass_hz: float | None, motion_gate: float | None,
) -> np.ndarray:
    """Batch model windows for one HbO row or one pair of chromophores."""
    total = signals.shape[-1]
    duration = total / sampling_rate_hz
    ahead = round(min(config.lookahead_seconds, duration) * sampling_rate_hz)
    hop = max(1, round(min(config.hop_seconds, duration) * sampling_rate_hz))
    if min(hop + ahead, total) > window_length:
        raise ValueError(
            "--lookahead and --hop place samples outside the model window. "
            "Reduce either duration so each emitted block fits in the window."
        )

    sos = None
    if (
        output_low_pass_hz is not None
        and sampling_rate_hz > 2 * output_low_pass_hz
    ):
        sos = butter(3, output_low_pass_hz, fs=sampling_rate_hz, output="sos")
    derivatives = None
    if motion_gate is not None and total > 1:
        derivatives = np.diff(signals.astype(np.float64, copy=False), axis=-1)
    history = round(FILTER_HISTORY_SECONDS * sampling_rate_hz)
    artifact = np.empty(signals.shape, dtype=np.float64)
    raw = np.empty_like(artifact)
    process_output = sos is not None or derivatives is not None
    output = np.empty_like(raw) if process_output else raw
    correction = np.zeros_like(raw[..., :1])

    batch_samples = hop * BATCH_SIZE
    for first in range(0, total, batch_samples):
        blocks = []
        windows = []
        for emitted in range(first, min(first + batch_samples, total), hop):
            end = min(emitted + hop, total)
            stop = min(end + ahead, total)
            start = max(0, stop - window_length)
            window, primary = _prepare_window(
                signals, start, stop, window_length, scale, sampling_rate_hz,
                input_mode,
            )
            blocks.append((emitted, end, start, stop, primary))
            windows.append(window)
        predictions = predict(np.stack(windows))
        for (emitted, end, start, stop, primary), prediction in zip(
            blocks, predictions, strict=True
        ):
            estimate = prediction[..., -(stop - start):].astype(np.float64)
            overlap = emitted - start
            if overlap:
                estimate += (
                    artifact[..., start:emitted].mean(axis=-1, keepdims=True)
                    - estimate[..., :overlap].mean(axis=-1, keepdims=True)
                )
            size = end - emitted
            artifact[..., emitted:end] = estimate[..., overlap:overlap + size]
            pending = primary[..., overlap:] - estimate[..., overlap:] * scale
            raw[..., emitted:end] = pending[..., :size]
            if not process_output:
                continue

            # Use the current window's estimate for samples still in lookahead.
            begin = max(0, emitted - 1 - history)
            filtered = np.concatenate(
                (raw[..., begin:emitted], pending), axis=-1
            )
            if sos is not None:
                filtered = sosfiltfilt(
                    sos, filtered, padlen=min(12, stop - begin - 1)
                )
            block = slice(emitted - begin, end - begin)
            if (
                motion_gate is not None
                and derivatives is not None
                and stop > 1
            ):
                sigma = derivative_scale(derivatives[..., :stop - 1])
                output[..., emitted:end], correction = _gated_block(
                    signals[..., begin:stop], filtered, block, sigma,
                    correction, sampling_rate_hz, motion_gate,
                )
            else:
                output[..., emitted:end] = filtered[..., block]
    return output
