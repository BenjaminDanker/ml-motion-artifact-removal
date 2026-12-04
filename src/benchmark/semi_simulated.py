"""Inject block responses into real motion and recover their amplitudes."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from benchmark.motion import (
    ChromophoreMotionRecording, MotionRun, SensorCheckedMotionRecording,
)
from benchmark.natural_motion import NaturalMotionRun
from benchmark.settings import BenchmarkV4Config, BenchmarkV5Config
from simulation.hrf import spm_response


@dataclass(frozen=True)
class ResponseDesign:
    """Shared onsets and regressors with signed, per-channel amplitudes."""

    onsets_sec: np.ndarray
    regressors: np.ndarray  # (chromophores, samples), ordered HbO, HbR
    amplitudes: np.ndarray  # (chromophores, channels), in M·mm


@dataclass(frozen=True)
class InjectedResult:
    """One injected design and the method outputs on its run."""

    design: ResponseDesign
    denoised: np.ndarray
    denoised_hbr: np.ndarray | None


def response_designs(
    run: MotionRun | NaturalMotionRun, shape: tuple[int, int],
    config: BenchmarkV4Config,
) -> Iterator[ResponseDesign]:
    """Draw three seeded designs on the run's sample grid."""
    return _response_designs(run, shape, config, detection=False)


def detection_designs(
    run: MotionRun | NaturalMotionRun, shape: tuple[int, int],
    config: BenchmarkV5Config,
) -> Iterator[ResponseDesign]:
    """Draw three weaker designs from a separate seed stream."""
    return _response_designs(run, shape, config, detection=True)


def _response_designs(
    run: MotionRun | NaturalMotionRun, shape: tuple[int, int],
    config: BenchmarkV4Config,
    *, detection: bool,
) -> Iterator[ResponseDesign]:
    channels, samples = shape
    rate = config.sampling_rate_hz
    block_samples = round(20 * rate)
    if not 1 <= block_samples <= samples:
        raise ValueError(
            f"A 20 s response block does not fit in {run.recording_path}."
        )
    last_onset = (samples - block_samples) / rate
    kernel = spm_response(rate)
    peak = np.convolve(np.ones(block_samples), kernel).max()
    if peak <= 0:
        raise ValueError("The sampling rate is too low for the block response.")
    kernel /= peak
    indices = np.arange(samples)
    low, high = config.simulation.hrf_amplitude_range_m_mm
    if not 0 <= low <= high < np.inf or high == 0:
        raise ValueError("Injected amplitudes must be finite and positive.")
    amplitude_range = (high / 4, high / 2) if detection else ((low + high) / 2, high)
    if isinstance(run, NaturalMotionRun):
        seed = np.random.SeedSequence(
            [config.random_seed, run.subject, run.run],
            spawn_key=(4, int(run.task == "movie"), int(detection)),
        )
    else:
        # Place detection draws in a branch beyond the three v4 children.
        seed = np.random.SeedSequence([
            config.random_seed, int(run.dataset[2:]), run.subject, run.run,
        ], spawn_key=(3,) if detection else ())
    for child in seed.spawn(3):
        rng = np.random.default_rng(child)
        onsets = [rng.uniform(0, min(15, last_onset))]
        onset = onsets[-1] + rng.uniform(30, 50)
        while onset <= last_onset:
            onsets.append(onset)
            onset += rng.uniform(30, 50)
        blocks = np.zeros(samples)
        for onset in onsets:
            start = round(onset * rate)
            blocks[start : start + block_samples] = 1
        hbo = np.convolve(blocks, kernel)[:samples]
        hbr = np.interp(indices - 0.5 * rate, indices, hbo, left=0)
        amplitudes = rng.uniform(*amplitude_range, size=channels)
        yield ResponseDesign(
            np.asarray(onsets), np.stack((hbo, hbr)),
            np.stack((amplitudes, -0.3 * amplitudes)),
        )


def response_glm(regressor: np.ndarray) -> np.ndarray:
    """Build the response, intercept, and linear drift design matrix."""
    drift = np.linspace(-1, 1, regressor.size)
    return np.column_stack((regressor, np.ones_like(drift), drift))


def fit_response_glm(
    design: np.ndarray, signals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit channel rows and return coefficients and residual sums of squares."""
    betas, residuals, rank, _ = np.linalg.lstsq(design, signals.T, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("The injected response GLM is rank deficient.")
    return betas, residuals


def response_fit(
    recording: ChromophoreMotionRecording, regressor: np.ndarray, start: int,
) -> tuple[slice | np.ndarray, np.ndarray] | None:
    """Select labeled samples for sensor-checked fits on the original grid."""
    rows = slice(start, None)
    design = response_glm(regressor[rows])
    if isinstance(recording, SensorCheckedMotionRecording):
        keep = (recording.movement | recording.quiet)[rows]
        design = design[keep]
        samples, columns = design.shape
        if samples <= columns or np.linalg.matrix_rank(design) != columns:
            return None
        return np.flatnonzero(keep) + start, design
    return rows, design


def amplitude_samples(
    recording: ChromophoreMotionRecording, result: InjectedResult, start: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Return per-channel pairs of coefficient error and true magnitude."""
    scores: dict[str, dict[str, np.ndarray]] = {
        "uncorrected": {}, "output": {},
    }
    for chromophore, reference, output, regressor, true in zip(
        ("hbo", "hbr"), (recording.reference, recording.reference_hbr),
        (result.denoised, result.denoised_hbr),
        result.design.regressors, result.design.amplitudes, strict=True,
    ):
        fit = response_fit(recording, regressor, start)
        if fit is None:
            for values in scores.values():
                values[chromophore] = np.empty((0, 2))
            continue
        rows, design = fit
        uncorrected = reference[:, rows] + true[:, None] * regressor[rows]
        signals = (
            uncorrected if output is None
            else np.concatenate((uncorrected, output[:, rows]))
        )
        betas, _ = fit_response_glm(design, signals)
        channels = true.size
        scores["uncorrected"][chromophore] = np.column_stack((
            betas[0, :channels] - true, np.abs(true),
        ))
        scores["output"][chromophore] = (
            np.column_stack((betas[0, channels:] - true, np.abs(true)))
            if output is not None else np.empty((0, 2))
        )
    return scores
