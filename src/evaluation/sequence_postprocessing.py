"""Filter final sequence predictions and gate their artifact estimates."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt


def derivative_scale(derivative: np.ndarray) -> np.ndarray:
    """Estimate the input noise from the derivative's median deviation."""
    deviation = np.abs(
        derivative - np.median(derivative, axis=-1, keepdims=True)
    )
    return 1.4826 * np.median(deviation, axis=-1, keepdims=True)


def gated_derivative(
    derivative: np.ndarray, sigma: np.ndarray, sampling_rate_hz: float,
    motion_gate: float,
) -> np.ndarray:
    """Retain changes whose smoothed envelope exceeds the input noise."""
    mean_width = max(1, round(sampling_rate_hz))
    max_width = max(1, round(2 * sampling_rate_hz))
    mean = uniform_filter1d(np.abs(derivative), mean_width)
    envelope = maximum_filter1d(mean, max_width)
    strength = np.divide(
        envelope, motion_gate * sigma,
        out=np.zeros_like(envelope), where=sigma != 0,
    )
    gate = uniform_filter1d(np.clip(strength - 1, 0, 1), mean_width)
    return gate * derivative


def postprocess_output(
    signals: np.ndarray,
    output: np.ndarray,
    sampling_rate_hz: float,
    *,
    output_low_pass_hz: float | None,
    motion_gate: float | None,
) -> np.ndarray:
    """Process each row along the last axis, independently for HbO and HbR."""
    if (
        output_low_pass_hz is not None
        and sampling_rate_hz > 2 * output_low_pass_hz
    ):
        sos = butter(3, output_low_pass_hz, fs=sampling_rate_hz, output="sos")
        output = sosfiltfilt(sos, output, padlen=min(12, output.shape[-1] - 1))
    if motion_gate is None or output.shape[-1] < 2:
        return output

    signals = signals.astype(np.float64, copy=False)
    sigma = derivative_scale(np.diff(signals, axis=-1))
    da = np.diff(signals - output, axis=-1)
    # Outputs are only defined up to an offset; anchor them at the first input sample.
    correction = np.cumsum(
        gated_derivative(da, sigma, sampling_rate_hz, motion_gate), axis=-1
    )
    artifact = np.concatenate(
        (np.zeros_like(output[..., :1]), correction), axis=-1
    )
    return np.where(sigma == 0, output, signals - artifact)
