"""Simulate spikes and baseline shifts on independent channels."""

import numpy as np

from config import ArtifactConfig


def _random_sign(rng: np.random.Generator) -> int:
    return 2 * int(rng.integers(2)) - 1


def _spike(
    time: np.ndarray, config: ArtifactConfig, rng: np.random.Generator
) -> np.ndarray:
    peak_time = rng.uniform(time[0], time[-1])
    decay = max(config.spike_max_decay_sec * rng.random(), np.finfo(float).eps)
    return _random_sign(rng) * config.amplitude * np.exp(-abs(time - peak_time) / decay)


def _baseline_shift(
    n_samples: int,
    sampling_rate: float,
    config: ArtifactConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, slice]:
    duration = rng.uniform(*config.shift_ramp_range_sec)
    start = int(rng.integers(n_samples))
    ramp_samples = int(np.floor(duration * sampling_rate + 0.5))
    amplitude = _random_sign(rng) * config.amplitude

    shift = np.zeros(n_samples)
    end = start + ramp_samples
    ramp = np.linspace(0, amplitude, ramp_samples, endpoint=False)
    shift[start:end] = ramp[: n_samples - start]
    shift[end:] = amplitude
    # The ramp reaches its final amplitude at end. The plateau follows it.
    return shift, slice(start, end + 1)


def simulate_motion_artifacts(
    time: np.ndarray,
    n_channels: int,
    config: ArtifactConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return summed artifacts and spike/ramp events as (samples, channels)."""
    sampling_rate = 1 / (time[1] - time[0])
    artifacts = np.zeros((len(time), n_channels))
    event_mask = np.zeros_like(artifacts, dtype=bool)
    spike_threshold = 0.05 * abs(config.amplitude)
    for channel in range(n_channels):
        for _ in range(config.spikes_per_channel):
            spike = _spike(time, config, rng)
            artifacts[:, channel] += spike
            if spike_threshold > 0:
                event_mask[:, channel] |= np.abs(spike) >= spike_threshold
        for _ in range(config.shifts_per_channel):
            shift, ramp = _baseline_shift(
                len(time), sampling_rate, config, rng
            )
            artifacts[:, channel] += shift
            if config.amplitude:
                event_mask[ramp, channel] = True
    return artifacts, event_mask
