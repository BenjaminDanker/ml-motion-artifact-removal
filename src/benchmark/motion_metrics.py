"""Indicators of motion removal and quiet-signal preservation."""

import numpy as np

from evaluation.metrics import pearson_by_signal


def motion_indicators(
    estimate: np.ndarray,
    reference: np.ndarray,
    movement: np.ndarray,
    quiet: np.ndarray,
) -> np.ndarray:
    """Return event/quiet power and quiet derivative correlation per channel."""
    changes = np.diff(estimate, axis=1)
    reference_changes = np.diff(reference, axis=1)
    event_changes = changes[:, movement[1:]]
    quiet_changes = changes[:, quiet[1:]]
    ratios = np.full(estimate.shape[0], np.nan)
    if event_changes.size and quiet_changes.size:
        event_power = np.mean(event_changes**2, axis=1)
        quiet_power = np.mean(quiet_changes**2, axis=1)
        np.divide(event_power, quiet_power, out=ratios, where=quiet_power > 0)
    kept = pearson_by_signal(quiet_changes, reference_changes[:, quiet[1:]])
    return np.column_stack((ratios, kept))


def summarize_motion(indicators: np.ndarray) -> dict[str, float | None]:
    """Report medians over channels with defined values."""
    summary = {}
    for name, values in zip(
        ("motion_left_in", "clean_stretches_kept_r"), indicators.T
    ):
        defined = values[np.isfinite(values)]
        summary[name] = float(np.median(defined)) if defined.size else None
    return summary
