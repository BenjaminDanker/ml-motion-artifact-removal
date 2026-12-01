"""Block-design hemodynamic response simulation."""

import numpy as np
from scipy.stats import gamma

from config import HrfConfig


def spm_response(sampling_rate: float) -> np.ndarray:
    """Sample the canonical SPM response through 32 seconds."""
    time = np.arange(int(np.floor(32 * sampling_rate)) + 1) / sampling_rate
    return gamma.pdf(time, 6) - gamma.pdf(time, 16) / 6


def simulate_hrf(n_samples: int, sampling_rate: float, config: HrfConfig) -> np.ndarray:
    """Convolve the original block onsets with the SPM canonical HRF."""
    if config.block_period_sec * sampling_rate < 1:
        raise ValueError("The HRF block period must span at least one sample.")
    # Place each onset in seconds and round it separately, so a period that is
    # not a whole number of samples does not drift the later blocks.
    duration_sec = n_samples / sampling_rate
    onset_times = np.arange(
        config.first_onset_sec, duration_sec - config.block_period_sec, config.block_period_sec
    )
    onsets = np.zeros(n_samples)
    onsets[np.round(onset_times * sampling_rate).astype(int)] = 1
    if not onsets.any():
        minimum_sec = config.first_onset_sec + config.block_period_sec
        raise ValueError(
            f"Runs of {n_samples / sampling_rate:.1f} s fit no HRF block; "
            f"at least {minimum_sec:g} s is needed."
        )

    response = spm_response(sampling_rate)
    peak = response.max()
    if peak <= 0:
        raise ValueError("The sampling rate is too low to capture the HRF peak.")
    response *= config.amplitude / peak
    return np.convolve(onsets, response)[:n_samples]
