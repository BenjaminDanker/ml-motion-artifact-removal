"""Randomized HRFs and motion artifacts for signal rows or training crops."""

from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np
from scipy.signal import butter, sosfiltfilt

from simulation.hrf import spm_response


@dataclass(frozen=True)
class RandomizedSimulationConfig:
    first_onset_range_sec: tuple[float, float] = (0, 15)
    onset_spacing_range_sec: tuple[float, float] = (10, 30)
    hrf_amplitude_range_m_mm: tuple[float, float] = (0, 1.5e-4)
    hrf_free_fraction: float = 0.2
    spikes_per_second: float = 1 / 30
    shifts_per_second: float = 1 / 60
    artifact_amplitude_range_m_mm: tuple[float, float] = (5e-5, 1e-3)
    spike_decay_range_sec: tuple[float, float] = (0.1, 1.5)
    shift_ramp_range_sec: tuple[float, float] = (0.25, 1.5)
    artifact_lowpass_probability: float = 1.0
    artifact_rate_scale_range: tuple[float, float] = field(
        default=(1.0, 1.0), kw_only=True
    )

    def __post_init__(self) -> None:
        if not 0 <= self.hrf_free_fraction <= 1:
            raise ValueError("The HRF-free fraction must be between 0 and 1.")
        if not 0 <= self.artifact_lowpass_probability <= 1:
            raise ValueError("Artifact low-pass probability must be between 0 and 1.")
        if min(self.first_onset_range_sec) < 0 or min(self.onset_spacing_range_sec) <= 0:
            raise ValueError("HRF onsets must start at or after zero and move forward.")
        if min(self.artifact_amplitude_range_m_mm) <= 0:
            raise ValueError("Log-uniform artifact amplitudes must be positive.")
        if min(*self.spike_decay_range_sec, *self.shift_ramp_range_sec) <= 0:
            raise ValueError("Spike decays and shift ramps need positive durations.")
        low, high = self.artifact_rate_scale_range
        if not 0 < low <= high < np.inf:
            raise ValueError(
                "Artifact rate scale bounds must be finite, positive and ordered."
            )

    def _with_scaled_artifact_rates(self, rng: np.random.Generator) -> Self:
        """Resolve one density scale for all motion in this simulation."""
        bounds = self.artifact_rate_scale_range
        if bounds == (1.0, 1.0):
            return self
        scale = float(np.exp(rng.uniform(*np.log(bounds))))
        return replace(
            self,
            spikes_per_second=self.spikes_per_second * scale,
            shifts_per_second=self.shifts_per_second * scale,
            artifact_rate_scale_range=(1.0, 1.0),
        )


@dataclass(frozen=True)
class RandomizedSimulation:
    """Clean and noisy rows, HRF design, amplitudes and event masks."""

    clean_signals: np.ndarray
    noisy_signals: np.ndarray
    hrf_regressors: np.ndarray
    hrf_amplitudes: np.ndarray
    artifact_event_mask: np.ndarray


def _hrf_design(
    samples: int,
    rate: float,
    amplitudes: np.ndarray,
    config: RandomizedSimulationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    regressors = np.zeros((amplitudes.size, samples))
    with_hrf = np.flatnonzero(amplitudes)
    if not with_hrf.size:
        return regressors
    kernel = spm_response(rate)
    peak = kernel.max()
    if peak <= 0:
        raise ValueError("The sampling rate is too low to capture the HRF peak.")
    kernel /= peak
    for row in with_hrf:
        onset = rng.uniform(*config.first_onset_range_sec)
        while onset < samples / rate:
            start = int(onset * rate)
            size = min(kernel.size, samples - start)
            regressors[row, start : start + size] += kernel[:size]
            onset += rng.uniform(*config.onset_spacing_range_sec)
    return regressors


def _artifacts(
    time: np.ndarray,
    rate: float,
    filtered: np.ndarray,
    config: RandomizedSimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return artifacts and event masks, low-passing the rows in ``filtered``.

    Each event is filtered on its own before its mask is taken, so the masks
    cover the samples the filter spreads it over.
    """
    artifacts = np.zeros((filtered.size, time.size))
    events = np.zeros_like(artifacts, dtype=bool)
    log_amplitudes = np.log(config.artifact_amplitude_range_m_mm)
    duration = time.size / rate
    if filtered.any():
        if rate <= 1:
            raise ValueError("The 0.5 Hz artifact low-pass needs a rate above 1 Hz.")
        sos = butter(3, 0.5, fs=rate, output="sos")
    for row in range(filtered.size):

        def shaped(artifact: np.ndarray) -> np.ndarray:
            if not filtered[row]:
                return artifact
            # SciPy's default padding for this filter is 12 samples.
            return sosfiltfilt(sos, artifact, padlen=min(12, time.size - 1))

        for _ in range(rng.poisson(duration * config.spikes_per_second)):
            amplitude = rng.choice((-1, 1)) * np.exp(rng.uniform(*log_amplitudes))
            peak_time = rng.uniform(0, time[-1])
            decay = rng.uniform(*config.spike_decay_range_sec)
            spike = shaped(amplitude * np.exp(-np.abs(time - peak_time) / decay))
            artifacts[row] += spike
            events[row] |= np.abs(spike) >= 0.05 * abs(amplitude)
        for _ in range(rng.poisson(duration * config.shifts_per_second)):
            amplitude = rng.choice((-1, 1)) * np.exp(rng.uniform(*log_amplitudes))
            start = int(rng.integers(time.size))
            duration_sec = rng.uniform(*config.shift_ramp_range_sec)
            ramp = max(1, int(np.floor(duration_sec * rate + 0.5)))
            end = start + ramp
            shift = np.zeros(time.size)
            shift[start:] = amplitude * np.minimum(np.arange(time.size - start) / ramp, 1)
            shift = shaped(shift)
            artifacts[row] += shift
            # The ramp and any filter transition count as the event; the
            # lasting offset after it does not.
            events[row, start : end + 1] = True
            magnitude = np.abs(shift)
            events[row] |= (magnitude >= 0.05 * abs(amplitude)) & (
                magnitude <= 0.95 * abs(amplitude)
            )
    return artifacts, events


def simulate_randomized(
    background: np.ndarray,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    config: RandomizedSimulationConfig = RandomizedSimulationConfig(),
) -> RandomizedSimulation:
    """Add randomized HRFs and artifacts to a (signals, samples) array."""
    if background.ndim != 2 or background.shape[1] == 0:
        raise ValueError("Expected a (signals, samples) array with at least one sample.")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("The sampling rate must be finite and positive.")

    config = config._with_scaled_artifact_rates(rng)
    rows, samples = background.shape
    time = np.arange(samples) / sampling_rate_hz
    amplitudes = rng.uniform(*config.hrf_amplitude_range_m_mm, size=rows)
    amplitudes[rng.random(rows) < config.hrf_free_fraction] = 0
    regressors = _hrf_design(samples, sampling_rate_hz, amplitudes, config, rng)
    amplitudes[~regressors.any(axis=1)] = 0
    clean = background + amplitudes[:, None] * regressors
    filtered = rng.random(rows) < config.artifact_lowpass_probability
    artifacts, events = _artifacts(time, sampling_rate_hz, filtered, config, rng)
    return RandomizedSimulation(
        clean, clean + artifacts, regressors, amplitudes, events
    )
