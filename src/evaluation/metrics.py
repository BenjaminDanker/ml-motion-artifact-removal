"""Offset-free simulated accuracy and per-signal Pearson correlation."""

import numpy as np


def pearson_by_signal(estimate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return Pearson r for each row, with NaN for undefined correlations."""
    correlations = np.full(estimate.shape[0], np.nan)
    if estimate.shape[1] < 2:
        return correlations
    valid = (np.ptp(estimate, axis=1) > 0) & (np.ptp(reference, axis=1) > 0)
    estimate = estimate[valid].astype(np.float64, copy=False)
    reference = reference[valid].astype(np.float64, copy=False)
    estimate -= estimate.mean(axis=1, keepdims=True)
    reference -= reference.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(estimate, axis=1) * np.linalg.norm(reference, axis=1)
    correlations[valid] = np.clip(
        np.sum(estimate * reference, axis=1) / denominator, -1, 1
    )
    return correlations


def dilate_events(event_mask: np.ndarray, samples: int) -> np.ndarray:
    """Include the event sample and the next given number of samples."""
    indices = np.arange(event_mask.shape[1])
    last_event = np.maximum.accumulate(
        np.where(event_mask, indices, -samples - 1), axis=1
    )
    return last_event >= indices - samples


def _rmse(squared_errors: np.ndarray) -> float | None:
    return float(np.sqrt(squared_errors.mean())) if squared_errors.size else None


def hrf_amplitude_errors(
    estimate: np.ndarray,
    clean: np.ndarray,
    regressors: np.ndarray,
    amplitudes: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Return fitted amplitude errors and true amplitudes for valid regressors."""
    time = np.linspace(-1, 1, clean.shape[1])
    drift = np.column_stack((np.ones_like(time), time, time**2))
    errors = []
    true_amplitudes = []
    for output, target, regressor, amplitude in zip(
        estimate, clean, regressors, amplitudes
    ):
        if amplitude <= 0 or not regressor.any():
            continue
        design = np.column_stack((regressor, drift))
        betas, _, rank, _ = np.linalg.lstsq(
            design, np.column_stack((output, target)), rcond=None
        )
        if rank == design.shape[1]:
            errors.append(betas[0, 0] - betas[0, 1])
            true_amplitudes.append(amplitude)
    return errors, true_amplitudes


def squared_offset_free_errors(
    estimate: np.ndarray, clean: np.ndarray
) -> np.ndarray:
    """Center each signal's residuals before squaring."""
    error = estimate.astype(np.float64) - clean
    return np.square(error - error.mean(axis=1, keepdims=True))


def score_simulated(
    estimate: np.ndarray,
    clean: np.ndarray,
    near_events: np.ndarray,
    hrf_regressors: np.ndarray,
    hrf_amplitudes: np.ndarray,
) -> dict[str, float | None]:
    """Pool squared errors after centering each row on the scored samples."""
    squared = squared_offset_free_errors(estimate, clean)
    correlations = pearson_by_signal(estimate, clean)
    defined = correlations[np.isfinite(correlations)]
    errors, true_amplitudes = hrf_amplitude_errors(
        estimate, clean, hrf_regressors, hrf_amplitudes
    )
    hrf_rmse = _rmse(np.square(errors))
    hrf_fraction = (
        float(hrf_rmse / np.mean(true_amplitudes)) if hrf_rmse is not None else None
    )
    return {
        "offset_free_rmse_m_mm": _rmse(squared),
        "near_artifacts_rmse_m_mm": _rmse(squared[near_events]),
        "away_from_artifacts_rmse_m_mm": _rmse(squared[~near_events]),
        "shape_pearson_r": float(defined.mean()) if defined.size else None,
        "hrf_amplitude_rmse_m_mm": hrf_rmse,
        "hrf_amplitude_error_fraction": hrf_fraction,
    }
