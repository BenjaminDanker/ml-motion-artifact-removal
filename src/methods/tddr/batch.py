"""Temporal Derivative Distribution Repair for batches of HbO rows."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

# Cedalion's order-3 zero-phase filter needs more samples than its default padding (12).
MINIMUM_SAMPLES = 13


def _repair_derivatives(
    derivatives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reweight derivatives until each row converges or runs 50 iterations."""
    pending = np.arange(derivatives.shape[0])
    weights = np.ones_like(derivatives)
    location = np.full(pending.size, np.inf)
    tolerance = np.sqrt(np.finfo(derivatives.dtype).eps)
    repaired = np.zeros_like(derivatives)
    applied = np.zeros(pending.size, dtype=bool)

    for step in range(50):
        previous = location
        location = (weights * derivatives).sum(axis=-1) / weights.sum(axis=-1)
        residuals = derivatives - location[:, None]
        deviation = np.abs(residuals)
        sigma = 1.4826 * np.median(deviation, axis=-1)
        too_small = sigma < 1e-10
        ratio = deviation / (4.685 * np.where(too_small, 1, sigma))[:, None]
        weights = ((1 - ratio**2) * (ratio < 1)) ** 2
        done = too_small | (
            np.abs(location - previous)
            < tolerance * np.maximum(np.abs(location), np.abs(previous))
        )
        if step == 49:
            done[:] = True
        if done.any():
            keep = done & ~too_small
            repaired[pending[keep]] = weights[keep] * residuals[keep]
            applied[pending[keep]] = True
            pending = pending[~done]
            if not pending.size:
                break
            derivatives, weights, location = (
                derivatives[~done], weights[~done], location[~done]
            )
    return repaired, applied


def tddr_batch(signals: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    """Run Cedalion's TDDR in float64, passing through short rows."""
    rows = np.asarray(signals, dtype=np.float64)
    if rows.ndim != 2 or not rows.shape[-1]:
        raise ValueError("Expected rows with at least one sample each.")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 1:
        raise ValueError("TDDR requires a sampling rate above 1 Hz.")
    output = rows.copy()
    samples = rows.shape[-1]
    if samples < MINIMUM_SAMPLES:
        return output

    varying = ~np.isclose(rows, rows[:, :1], rtol=1e-8, atol=1e-12).all(axis=-1)
    if not varying.any():
        return output
    rows = rows[varying]
    means = rows.mean(axis=-1, keepdims=True)
    centered = rows - means
    # Cedalion estimates the sampling rate from the uniform time coordinates.
    rate = 1 / np.diff(np.arange(samples) / sampling_rate_hz).mean()
    low = sosfiltfilt(butter(3, 0.5 / (rate / 2), output="sos"), centered)
    repaired, applied = _repair_derivatives(np.diff(low, axis=-1))
    integrated = np.pad(repaired[applied], ((0, 0), (1, 0))).cumsum(axis=-1)
    integrated -= integrated.mean(axis=-1, keepdims=True)
    rows = centered + means
    high = centered[applied] - low[applied]
    rows[applied] = integrated + high + means[applied]
    output[varying] = rows
    return output
