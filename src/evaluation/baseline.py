"""Align a prediction to an early quiet input window with one constant."""

import numpy as np

BASELINE_SECONDS = 5
MOTION_MARGIN_SECONDS = 3
MAD_TO_SIGMA = 1.4826
MAX_BASELINE_CHANGE_SIGMAS = 8


def premotion_window(
    time: np.ndarray, movement: np.ndarray, *, start: int,
) -> slice | None:
    """Return a five-second window before the first marked movement."""
    if start >= time.size:
        return None

    motion_samples = np.flatnonzero(movement)
    if motion_samples.size == 0:
        return None

    baseline_end = time[start] + BASELINE_SECONDS
    first_motion_time = time[motion_samples[0]]
    if first_motion_time < baseline_end + MOTION_MARGIN_SECONDS:
        return None

    stop = int(np.searchsorted(time, baseline_end))
    if stop - start < 2:
        return None
    return slice(start, stop)


def align_baseline(
    reference: np.ndarray, prediction: np.ndarray, window: slice,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned signals, subtracted offsets, and an eligibility mask.

    Time is the last axis. Each eligible signal gets one offset for its entire
    duration. Ineligible signals receive a zero offset.
    """
    reference_window = reference[..., window]
    prediction_window = prediction[..., window]

    # Compare baseline jumps against the typical variation across the run.
    sample_changes = np.diff(reference, axis=-1)
    median_change = np.median(sample_changes, axis=-1, keepdims=True)
    change_deviations = np.abs(sample_changes - median_change)
    noise_scale = MAD_TO_SIGMA * np.median(change_deviations, axis=-1)

    baseline_changes = np.diff(reference_window, axis=-1)
    largest_baseline_jump = np.max(np.abs(baseline_changes - median_change), axis=-1)
    stable_baseline = (noise_scale > 0) & (
        largest_baseline_jump <= MAX_BASELINE_CHANGE_SIGMAS * noise_scale
    )

    eligible = (
        np.isfinite(reference_window).all(axis=-1)
        & np.isfinite(prediction_window).all(axis=-1)
        & stable_baseline
    )
    baseline_difference = np.median(prediction_window - reference_window, axis=-1)
    offsets = np.where(eligible, baseline_difference, 0)
    return prediction - offsets[..., None], offsets, eligible
