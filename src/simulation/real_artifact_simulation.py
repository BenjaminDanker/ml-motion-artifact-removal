"""Mix sampled motion segments into the randomized training simulation."""

from dataclasses import replace

import numpy as np

from simulation.artifact_bank import ArtifactBank
from simulation.randomized import (
    RandomizedSimulation,
    RandomizedSimulationConfig,
    simulate_randomized,
)


def simulate_with_artifact_bank(
    background: np.ndarray,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    config: RandomizedSimulationConfig = RandomizedSimulationConfig(),
    *,
    bank: ArtifactBank | None = None,
    fraction: float = 0.5,
) -> RandomizedSimulation:
    """Use part of the synthetic event rate for real, already filtered events."""
    if bank is None:
        return simulate_randomized(background, sampling_rate_hz, rng, config)
    if not 0 <= fraction <= 1:
        raise ValueError("The artifact bank fraction must be between 0 and 1.")
    if fraction == 0:
        return simulate_randomized(background, sampling_rate_hz, rng, config)
    if not bank.segments:
        raise ValueError("The artifact bank has no usable segments.")
    if bank.sampling_rate_hz != sampling_rate_hz:
        raise ValueError("The artifact bank sampling rate must match the crop rate.")

    config = config._with_scaled_artifact_rates(rng)
    spikes = (1 - fraction) * config.spikes_per_second
    shifts = (1 - fraction) * config.shifts_per_second
    synthetic = replace(
        config,
        spikes_per_second=spikes,
        shifts_per_second=shifts,
        artifact_lowpass_probability=(
            config.artifact_lowpass_probability if spikes or shifts else 0
        ),
    )
    result = simulate_randomized(background, sampling_rate_hz, rng, synthetic)
    samples = background.shape[1]
    expected = (
        fraction * (config.spikes_per_second + config.shifts_per_second)
        * samples / sampling_rate_hz
    )
    for noisy, events in zip(
        result.noisy_signals, result.artifact_event_mask, strict=True
    ):
        for _ in range(rng.poisson(expected)):
            segment = bank.sample(rng)
            scale = rng.choice((-1, 1)) * np.exp(rng.uniform(np.log(0.5), np.log(2)))
            values = segment.samples
            start = int(rng.integers(1 - values.size, samples))
            first = max(start, 0)
            end = min(start + values.size, samples)
            window_end = max(first, start + segment.window_samples)
            noisy[first:end] += scale * values[first - start:end - start]
            noisy[end:] += scale * values[-1]
            events[first:window_end] = True
    return result
