"""Build uniform time grids and interpolate HbO signals onto them."""

import numpy as np


def uniform_time_grid(duration: float, sampling_rate_hz: float) -> np.ndarray:
    """Return a zero-based grid through the last sample within the duration."""
    # Allow for rounding when the recording ends exactly on a grid point.
    last_sample = np.nextafter(duration * sampling_rate_hz, np.inf)
    return np.arange(int(np.floor(last_sample)) + 1) / sampling_rate_hz


def interpolate_hbo(
    source_time: np.ndarray, hbo: np.ndarray, target_time: np.ndarray
) -> np.ndarray:
    """Interpolate each channel of a (time, channel) HbO array."""
    if np.array_equal(target_time, source_time):
        return hbo
    return np.column_stack([
        np.interp(target_time, source_time, signal) for signal in hbo.T
    ])
