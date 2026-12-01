"""Summarize held-out denoising accuracy in the original signal units."""

import numpy as np


def _mean_pearson(predicted: np.ndarray, clean: np.ndarray) -> float | None:
    predicted_centered = predicted - predicted.mean(axis=1, keepdims=True)
    clean_centered = clean - clean.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(predicted_centered, axis=1) * np.linalg.norm(
        clean_centered, axis=1
    )
    defined = (np.ptp(predicted, axis=1) > 0) & (np.ptp(clean, axis=1) > 0)
    if not defined.any():
        return None
    numerator = np.sum(predicted_centered * clean_centered, axis=1)
    correlations = numerator[defined] / denominator[defined]
    return float(np.clip(correlations, -1, 1).mean())


def _rmse_metrics(
    noisy_errors: np.ndarray, denoised_errors: np.ndarray
) -> dict[str, float | None]:
    noisy_rmse = float(np.sqrt(noisy_errors.mean())) if noisy_errors.size else None
    denoised_rmse = (
        float(np.sqrt(denoised_errors.mean())) if denoised_errors.size else None
    )
    return {
        "noisy_rmse_m_mm": noisy_rmse,
        "denoised_rmse_m_mm": denoised_rmse,
        "relative_rmse_reduction_percent": (
            100 * (1 - denoised_rmse / noisy_rmse)
            if noisy_rmse is not None and noisy_rmse > 0 and denoised_rmse is not None
            else None
        ),
    }


def compute_metrics(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    skip_leading_samples: int,
    artifact_event_mask: np.ndarray,
) -> dict[str, float | None | dict[str, float | None]]:
    """Score full windows overall and by whether they contain an artifact event.

    Away-from-artifact samples can still carry a constant offset from an
    earlier baseline shift. Empty regions have undefined RMSE and reduction.
    """
    if clean.ndim != 2 or clean.shape != noisy.shape or clean.shape != denoised.shape:
        raise ValueError("Metrics require matching arrays of signal rows.")
    if not clean.shape[0] or not 0 <= skip_leading_samples < clean.shape[1]:
        raise ValueError("Metrics require signals with at least one full window each.")
    if artifact_event_mask.shape != clean.shape or artifact_event_mask.dtype != bool:
        raise ValueError(
            "Metrics require a boolean artifact event mask matching the signals."
        )

    start = skip_leading_samples
    sample_indices = np.arange(clean.shape[1])
    last_event = np.where(artifact_event_mask, sample_indices, -1)
    np.maximum.accumulate(last_event, axis=1, out=last_event)
    window_starts = sample_indices[: clean.shape[1] - start]
    near = last_event[:, start:] >= window_starts

    noisy = noisy[:, start:].astype(np.float64)
    denoised = denoised[:, start:].astype(np.float64)
    clean = clean[:, start:].astype(np.float64)
    noisy_errors = np.square(noisy - clean)
    denoised_errors = np.square(denoised - clean)
    away = ~near
    return {
        **_rmse_metrics(noisy_errors, denoised_errors),
        "denoised_mean_pearson_r": _mean_pearson(denoised, clean),
        "noisy_mean_pearson_r": _mean_pearson(noisy, clean),
        "near_artifacts": {
            "sample_fraction": float(near.mean()),
            **_rmse_metrics(noisy_errors[near], denoised_errors[near]),
        },
        "away_from_artifacts": {
            "sample_fraction": float(away.mean()),
            **_rmse_metrics(noisy_errors[away], denoised_errors[away]),
        },
    }
