"""Draw run motion events and convert their wavelength amplitudes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import butter, sosfiltfilt

if TYPE_CHECKING:
    from simulation.run import RunSimulationConfig

def _event_channels(
    channels: int, events_per_row: float, config: RunSimulationConfig,
    rng: np.random.Generator, rate: float,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Yield the affected rows, signed gains, sample jitters and sharing per event."""
    if not config.shared_motion:
        for row in range(channels):
            for _ in range(rng.poisson(events_per_row)):
                gain = np.array([rng.choice((-1, 1))])
                yield np.array([row]), gain, np.zeros(1, int), False
        return
    if channels == 0:
        return
    local = config.local_event_fraction
    active = config.shared_active_probability
    # Divide the desired total row hits by the expected hits per run event.
    mean_hits = (1 - local) * active * channels + local
    for _ in range(rng.poisson(events_per_row * channels / mean_hits)):
        if rng.random() < local:
            rows = np.array([rng.integers(channels)])
            gains = np.array([rng.choice((-1.0, 1.0))])
            yield rows, gains, np.zeros(1, int), False
            continue
        rows = np.flatnonzero(rng.random(channels) < active)
        max_delay = round(config.shared_delay_max_sec * rate)
        jitter = rng.integers(0, max_delay + 1, size=rows.size)
        gains = np.exp(rng.uniform(*np.log(config.shared_gain_range), size=rows.size))
        gains[rng.random(rows.size) >= config.shared_positive_probability] *= -1
        if rows.size:
            # The event amplitude is the most affected channel's peak.
            gains /= np.abs(gains).max()
        yield rows, gains, jitter, True


def run_artifacts(
    samples: int, rate: float, filtered: np.ndarray, config: RunSimulationConfig,
    rng: np.random.Generator, wavelengths: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return HbO and optional HbR motion, and per-channel event masks."""
    time = np.arange(samples) / rate
    hbo = np.zeros((filtered.size, samples))
    events = np.zeros_like(hbo, dtype=bool)
    hbr = None
    if config.chromophore_artifacts:
        from preprocessing.hemoglobin import od_to_hemoglobin_matrix

        pairs = config.artifact_wavelength_pairs
        if pairs:
            # Use a child stream so the pair draw leaves the HRF draws intact.
            pair_rng, = rng.spawn(1)
            wavelengths = pairs[pair_rng.integers(len(pairs))]
        conversion = od_to_hemoglobin_matrix(wavelengths)
        hbo_per_equal_od = abs(conversion[0].sum())
        if hbo_per_equal_od == 0:
            raise ValueError("Equal OD changes have zero HbO sensitivity.")
        hbr = np.zeros_like(hbo)
        log_ratios = np.log(config.artifact_wavelength_ratio_range)
    # At or below 1 Hz the sampled band is already within the low-pass band.
    may_filter = filtered.any() or (
        config.shared_motion and config.artifact_lowpass_probability > 0
    )
    sos = butter(3, 0.5, fs=rate, output="sos") if rate > 1 and may_filter else None
    log_amplitudes = np.log(config.artifact_amplitude_range_m_mm)
    log_shared_amplitudes = np.log(config.shared_amplitude_range_m_mm)
    for is_spike, event_rate, width_range in (
        (True, config.spikes_per_second, config.spike_decay_range_sec),
        (False, config.shifts_per_second, config.shift_ramp_range_sec),
    ):
        for rows, gains, jitters, shared in _event_channels(
            filtered.size, samples / rate * event_rate, config, rng, rate
        ):
            # A shared event's amplitude is that of its most affected channel.
            amplitude = np.exp(rng.uniform(
                *(log_shared_amplitudes if shared else log_amplitudes)
            ))
            # One shared movement has one waveform, low-passed in every channel or none.
            event_filtered = (
                rng.random() < config.artifact_lowpass_probability if shared else None
            )
            if hbr is not None:
                ratio = np.exp(rng.uniform(*log_ratios))
                # For ratio 1 this OD draw maps to the original HbO amplitude.
                od = amplitude / hbo_per_equal_od * np.array([1, ratio])
                amplitude, hbr_amplitude = conversion @ od
            width = rng.uniform(*width_range)
            # Channels at different places on the head see different durations.
            widths = width * (
                np.exp(rng.uniform(*np.log(config.shared_width_scale_range), size=rows.size))
                if shared else np.ones(rows.size)
            )
            if is_spike:
                peak = rng.uniform(0, time[-1])
            else:
                onset = int(rng.integers(samples))

            for row, gain, jitter, row_width in zip(rows, gains, jitters, widths, strict=True):
                if is_spike:
                    # A delayed peak may fall after the end; its rise still shows.
                    event_peak = peak + jitter / rate
                    shape = np.exp(-np.abs(time - event_peak) / row_width)
                else:
                    ramp = max(1, int(np.floor(row_width * rate + 0.5)))
                    start = min(onset + jitter, samples - 1)
                    shape = np.zeros(samples)
                    shape[start:] = np.minimum(np.arange(samples - start) / ramp, 1)
                    events[row, start : start + ramp + 1] = True
                if sos is not None and (event_filtered if shared else filtered[row]):
                    shape = sosfiltfilt(sos, shape, padlen=min(12, samples - 1))
                hbo[row] += gain * amplitude * shape
                if hbr is not None:
                    hbr[row] += gain * hbr_amplitude * shape
                magnitude = np.abs(shape)
                near = magnitude >= 0.05
                if not is_spike:
                    near &= magnitude <= 0.95
                events[row] |= near
    return hbo, hbr, events
