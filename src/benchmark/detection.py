"""Fit response t-statistics and score detection in real motion."""

import numpy as np
from scipy.stats import rankdata

from benchmark.motion import ChromophoreMotionRecording
from benchmark.semi_simulated import InjectedResult, fit_response_glm, response_fit

DetectionSamples = dict[str, dict[str, np.ndarray]]


def _response_t_statistics(design: np.ndarray, signals: np.ndarray) -> np.ndarray:
    degrees_of_freedom = design.shape[0] - design.shape[1]
    if degrees_of_freedom <= 0:
        raise ValueError("The response GLM needs residual degrees of freedom.")
    betas, residuals = fit_response_glm(design, signals)
    # The squared row norm equals the regressor's diagonal entry in (XᵀX)⁻¹.
    scale = np.linalg.norm(np.linalg.pinv(design)[0])
    standard_errors = scale * np.sqrt(residuals / degrees_of_freedom)
    coefficients = betas[0]
    exact_fit = np.where(coefficients == 0, 0, np.copysign(np.inf, coefficients))
    return np.divide(
        coefficients, standard_errors, out=exact_fit, where=standard_errors > 0,
    )


def detection_samples(
    recording: ChromophoreMotionRecording,
    injection: InjectedResult,
    denoised: np.ndarray,
    denoised_hbr: np.ndarray | None,
    start: int,
) -> DetectionSamples:
    """Return positive and negative t-statistic rows for each chromophore."""
    scores: DetectionSamples = {"uncorrected": {}, "output": {}}
    for chromophore, sign, reference, plain, injected, regressor, amplitude in zip(
        ("hbo", "hbr"), (1, -1), (recording.reference, recording.reference_hbr),
        (denoised, denoised_hbr), (injection.denoised, injection.denoised_hbr),
        injection.design.regressors, injection.design.amplitudes, strict=True,
    ):
        fit = response_fit(recording, regressor, start)
        if fit is None:
            for values in scores.values():
                values[chromophore] = np.empty((2, 0))
            continue
        rows, design = fit
        regressor = regressor[rows]
        reference = reference[:, rows]
        uncorrected = (reference + amplitude[:, None] * regressor, reference)
        output = (
            (injected[:, rows], plain[:, rows])
            if plain is not None and injected is not None else ()
        )
        signals = uncorrected + output
        statistics = sign * _response_t_statistics(
            design, np.concatenate(signals),
        ).reshape(len(signals), amplitude.size)
        scores["uncorrected"][chromophore] = statistics[:2]
        scores["output"][chromophore] = (
            statistics[2:] if output else np.empty((2, 0))
        )
    return scores


def detection_scores(
    positive: np.ndarray, negative: np.ndarray,
) -> dict[str, float | None]:
    """Score rank-based AUC and detection above the 95th percentile of negatives."""
    if not positive.size or not negative.size:
        return {"auc": None, "tpr_at_5pct_fpr": None}
    count = positive.size
    ranks = rankdata(np.concatenate((positive, negative)))
    auc = (ranks[:count].sum() - count * (count + 1) / 2) / (count * negative.size)
    # Linear interpolation also handles repeated infinite t-statistics.
    threshold = np.interp(
        0.95 * (negative.size - 1), np.arange(negative.size), np.sort(negative),
    )
    if np.isnan(threshold):
        # Interpolation between opposite infinities has no finite cutoff.
        threshold = np.inf
    return {"auc": float(auc), "tpr_at_5pct_fpr": float(np.mean(positive > threshold))}
