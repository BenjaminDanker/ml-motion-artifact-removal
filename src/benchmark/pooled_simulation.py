"""Pool simulated benchmark statistics across signal lengths."""

from dataclasses import dataclass

import numpy as np

from evaluation.metrics import (
    hrf_amplitude_errors,
    pearson_by_signal,
    squared_offset_free_errors,
)

_RMSE_KEYS = (
    "offset_free_rmse_m_mm", "near_artifacts_rmse_m_mm",
    "away_from_artifacts_rmse_m_mm", "hrf_amplitude_rmse_m_mm",
)


@dataclass(frozen=True)
class SimulationScores:
    """Sums and counts for pooling samples and signal-level scores."""

    squared_errors: np.ndarray
    counts: np.ndarray
    correlations: np.ndarray
    true_amplitudes: np.ndarray

    @classmethod
    def calculate(
        cls, estimate: np.ndarray, clean: np.ndarray, near: np.ndarray,
        regressors: np.ndarray, amplitudes: np.ndarray,
    ) -> "SimulationScores":
        """Score rows on a shared grid before pooling with other lengths."""
        squared = squared_offset_free_errors(estimate, clean)
        correlations = pearson_by_signal(estimate, clean)
        errors, true_amplitudes = hrf_amplitude_errors(
            estimate, clean, regressors, amplitudes
        )
        buckets = (squared, squared[near], squared[~near], np.square(errors))
        return cls(
            np.array([bucket.sum() for bucket in buckets]),
            np.array([bucket.size for bucket in buckets]),
            correlations[np.isfinite(correlations)],
            np.asarray(true_amplitudes),
        )


def pool_scores(scores: list[SimulationScores]) -> dict[str, float | None]:
    """Pool squared errors by sample count and correlations by signal count."""
    sums = np.sum([score.squared_errors for score in scores], axis=0)
    counts = np.sum([score.counts for score in scores], axis=0)
    metrics = {
        key: float(np.sqrt(total / count)) if count else None
        for key, total, count in zip(_RMSE_KEYS, sums, counts, strict=True)
    }
    correlations = np.concatenate([score.correlations for score in scores])
    amplitudes = np.concatenate([score.true_amplitudes for score in scores])
    hrf_rmse = metrics["hrf_amplitude_rmse_m_mm"]
    metrics["shape_pearson_r"] = (
        float(correlations.mean()) if correlations.size else None
    )
    metrics["hrf_amplitude_error_fraction"] = (
        float(hrf_rmse / amplitudes.mean()) if hrf_rmse is not None else None
    )
    return metrics
