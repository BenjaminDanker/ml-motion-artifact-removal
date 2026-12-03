"""Optional two-chromophore and multichannel motion simulation."""

from dataclasses import dataclass, replace

import numpy as np

from simulation.hrf import spm_response
from simulation.randomized import (
    RandomizedSimulation,
    RandomizedSimulationConfig,
    _artifacts,
    _hrf_design,
    simulate_randomized,
)
from simulation.run_motion import run_artifacts


@dataclass(frozen=True)
class RunSimulationConfig(RandomizedSimulationConfig):
    hbr_hrf: bool = False
    chromophore_artifacts: bool = False
    shared_motion: bool = False
    hbr_delay_range_sec: tuple[float, float] = (0, 1)
    artifact_wavelength_ratio_range: tuple[float, float] = (0.8, 1.25)
    local_event_fraction: float = 0.3
    # Calibrated on the ds007420 training subjects' instructed movements: the
    # most affected channel peaks at 2.8e-4 to 1.6e-3 M·mm (10th-90th
    # percentile), other channels at 8-58% of it (median 25%), and 60-67% move
    # in the same direction as the most affected one.
    shared_amplitude_range_m_mm: tuple[float, float] = (1.5e-4, 3e-3)
    shared_gain_range: tuple[float, float] = (0.05, 1)
    shared_active_probability: float = 1.0
    shared_positive_probability: float = 0.65
    # Per channel, a real movement's waveform matches the strongest channel's
    # with median |r| 0.87 (25th percentile 0.64), offset by a median 0.23 s
    # and lasting 0.7-2.3 times as long (10th-90th percentile). These ranges
    # give median |r| 0.93 without and 0.71 with modest background signal.
    shared_delay_max_sec: float = 1.0
    shared_width_scale_range: tuple[float, float] = (0.5, 2.0)
    artifact_wavelength_pairs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.local_event_fraction <= 1:
            raise ValueError("Local event fraction must be between 0 and 1.")
        if not 0 < self.shared_active_probability <= 1:
            raise ValueError("Shared active probability must be in (0, 1].")
        if not 0 <= self.shared_positive_probability <= 1:
            raise ValueError("Shared positive probability must be between 0 and 1.")
        if not 0 <= self.shared_delay_max_sec < np.inf:
            raise ValueError("Shared delay must be finite and nonnegative.")
        for low, high in (
            self.shared_amplitude_range_m_mm, self.shared_gain_range,
            self.shared_width_scale_range,
        ):
            if not 0 < low <= high < np.inf:
                raise ValueError("Shared amplitude, gain and width bounds must be positive.")
        low, high = self.hbr_delay_range_sec
        if not 0 <= low <= high < np.inf:
            raise ValueError("HbR delay bounds must be finite, ordered and nonnegative.")
        low, high = self.artifact_wavelength_ratio_range
        if not 0 < low <= high < np.inf:
            raise ValueError("Wavelength ratio bounds must be finite and positive.")
        for short, long in self.artifact_wavelength_pairs:
            if not 0 < short < long < np.inf:
                raise ValueError(
                    "Artifact wavelength pairs must be finite and increasing."
                )


SHARED_MOTION = RunSimulationConfig(
    hbr_hrf=True, chromophore_artifacts=True, shared_motion=True,
)
# Broaden the optical model across a chromophore zero so HbO and HbR can
# move together or in opposite directions, without fitting to a test set.
BROAD_MOTION = replace(
    SHARED_MOTION,
    artifact_wavelength_pairs=((760, 850), (690, 830)),
    artifact_wavelength_ratio_range=(0.3, 1.5),
)


@dataclass(frozen=True)
class RunSimulation:
    """Simulated HbO and optional HbR on the same grid and event mask."""

    hbo: RandomizedSimulation
    hbr: RandomizedSimulation | None


def _simulate_hbr_hrf(
    regressors: np.ndarray, amplitudes: np.ndarray, rate: float,
    config: RunSimulationConfig, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    rows, samples = regressors.shape
    delays = rng.uniform(*config.hbr_delay_range_sec, size=rows) * rate
    hbr_amplitudes = amplitudes * rng.uniform(-0.5, -0.2, size=rows)
    indices = np.arange(samples)
    hbr_regressors = np.empty_like(regressors)
    for row, delay in enumerate(delays):
        hbr_regressors[row] = np.interp(
            indices - delay, indices, regressors[row], left=0
        )
    return hbr_regressors, hbr_amplitudes


def simulate_run(
    background_hbo: np.ndarray,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    config: RunSimulationConfig = RunSimulationConfig(),
    *,
    background_hbr: np.ndarray | None = None,
    wavelengths: tuple[float, float] = (760, 850),
) -> RunSimulation:
    """Add simulated responses and motion to a (channels, samples) run."""
    if background_hbo.ndim != 2 or background_hbo.shape[1] == 0:
        raise ValueError("Expected a (channels, samples) block with at least one sample.")
    rate = sampling_rate_hz
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("The sampling rate must be finite and positive.")
    if background_hbr is None:
        if config.hbr_hrf or config.chromophore_artifacts:
            raise ValueError("Two-chromophore simulation requires an HbR background.")
    elif background_hbr.shape != background_hbo.shape:
        raise ValueError("HbO and HbR backgrounds must have the same shape.")

    run_motion = config.shared_motion or config.chromophore_artifacts
    if run_motion or rate <= 1:
        config = config._with_scaled_artifact_rates(rng)
        rows, samples = background_hbo.shape
        amplitudes = rng.uniform(*config.hrf_amplitude_range_m_mm, size=rows)
        amplitudes[rng.random(rows) < config.hrf_free_fraction] = 0
        # At very low rates the canonical kernel may have no sampled peak.
        regressors = (
            _hrf_design(samples, rate, amplitudes, config, rng)
            if rate >= 1 or spm_response(rate).max() > 0
            else np.zeros_like(background_hbo, dtype=float)
        )
        amplitudes[~regressors.any(axis=1)] = 0
        clean = background_hbo + amplitudes[:, None] * regressors
        filtered = rng.random(rows) < config.artifact_lowpass_probability
        if run_motion:
            hbo_motion, hbr_motion, mask = run_artifacts(
                samples, rate, filtered, config, rng, wavelengths
            )
        else:
            hbo_motion, mask = _artifacts(
                np.arange(samples) / rate, rate, np.zeros_like(filtered), config, rng
            )
            hbr_motion = None
        hbo = RandomizedSimulation(
            clean, clean + hbo_motion, regressors, amplitudes, mask
        )
    else:
        hbo = simulate_randomized(background_hbo, rate, rng, config)
        hbr_motion = None

    hbr = None
    if (
        background_hbr is not None and hbr_motion is None
        and hbo.artifact_event_mask.any()
    ):
        # HbR would stay motion-free while HbO has artifacts.
        raise ValueError("Artifacts with an HbR background need chromophore_artifacts.")
    if background_hbr is not None:
        if config.hbr_hrf:
            regressors, amplitudes = _simulate_hbr_hrf(
                hbo.hrf_regressors, hbo.hrf_amplitudes, rate, config, rng
            )
        else:
            regressors = np.zeros_like(hbo.hrf_regressors)
            amplitudes = np.zeros_like(hbo.hrf_amplitudes)
        clean = background_hbr + amplitudes[:, None] * regressors
        noisy = clean + hbr_motion if hbr_motion is not None else clean
        mask = (
            hbo.artifact_event_mask if hbr_motion is not None
            else np.zeros_like(hbo.artifact_event_mask)
        )
        hbr = RandomizedSimulation(clean, noisy, regressors, amplitudes, mask)
    return RunSimulation(hbo, hbr)
