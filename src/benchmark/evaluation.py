"""Score simulated signals and real-motion channels by subject and overall."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from benchmark.motion import MotionRecording, MotionRun
from benchmark.motion_metrics import motion_indicators, summarize_motion
from benchmark.pooled_simulation import SimulationScores, pool_scores
from benchmark.settings import BenchmarkConfig, BenchmarkV2Config
from benchmark.simulated import SimulatedBenchmark, SimulatedGroups, SimulatedRunBenchmark
from evaluation.metrics import dilate_events, score_simulated


@dataclass(frozen=True)
class MotionResult:
    run: MotionRun
    recording: MotionRecording
    denoised: np.ndarray
    denoised_hbr: np.ndarray | None = None


def _grouped_metrics(
    datasets: np.ndarray, subjects: np.ndarray,
    score: Callable[[np.ndarray], dict[str, dict[str, float | None]]],
) -> dict[str, object]:
    per_dataset = {}
    per_subject = {}
    for name in np.unique(datasets):
        keep = datasets == name
        per_dataset[name] = score(keep)
        per_subject[name] = {
            int(subject): score(keep & (subjects == subject))
            for subject in np.unique(subjects[keep])
        }
    return {
        **score(np.ones(datasets.size, dtype=bool)),
        "per_dataset": per_dataset,
        "per_subject": per_subject,
    }


def simulated_metrics(
    data: SimulatedBenchmark, denoised: np.ndarray, config: BenchmarkConfig
) -> dict[str, object]:
    """Score the simulated benchmark on the same sample indices for each method."""
    start = config.skip_leading_samples
    near = dilate_events(data.artifact_event_mask, config.artifact_dilation_samples)

    def score(rows: np.ndarray | slice) -> dict[str, dict[str, float | None]]:
        return {
            label: score_simulated(
                estimate[rows, start:],
                data.clean_signals[rows, start:],
                near[rows, start:],
                data.hrf_regressors[rows, start:],
                data.hrf_amplitudes[rows],
            )
            for label, estimate in (
                ("uncorrected", data.noisy_signals), ("output", denoised)
            )
        }

    return {
        **score(slice(None)),
        "per_subject": {
            subject: score(data.subject_numbers == subject)
            for subject in config.subjects
        },
    }


def real_motion_metrics(
    results: list[MotionResult], config: BenchmarkConfig
) -> dict[str, object]:
    """Pool channel indicators across runs of different lengths."""
    start = config.skip_leading_samples
    all_indicators: dict[str, list[np.ndarray]] = {"uncorrected": [], "output": []}
    subjects = np.array([result.run.subject for result in results])
    for result in results:
        recording = result.recording
        reference = recording.reference[:, start:]
        for label, estimate in (
            ("uncorrected", reference), ("output", result.denoised[:, start:])
        ):
            indicators = motion_indicators(
                estimate, reference, recording.movement[start:],
                recording.quiet[start:],
            )
            all_indicators[label].append(indicators)

    def score(keep: np.ndarray) -> dict[str, dict[str, float | None]]:
        return {
            label: summarize_motion(np.concatenate([
                values for values, selected in zip(indicators, keep) if selected
            ]))
            for label, indicators in all_indicators.items()
        }

    if isinstance(config, BenchmarkV2Config):
        datasets = np.array([result.run.dataset for result in results])
        return _grouped_metrics(datasets, subjects, score)

    return {
        **score(np.ones(len(results), dtype=bool)),
        "per_subject": {
            subject: score(subjects == subject) for subject in config.subjects
        },
    }


def simulated_group_metrics(
    groups: SimulatedGroups, denoised: list[np.ndarray], config: BenchmarkV2Config,
    *, hbr: bool = False,
) -> dict[str, object]:
    """Score each simulated signal on its own grid before pooling."""
    start = config.skip_leading_samples
    scores: dict[str, list[SimulationScores]] = {"uncorrected": [], "output": []}
    subjects = []
    datasets = []
    for (name, data), output in zip(groups, denoised, strict=True):
        subjects.append(data.subject_numbers[0])
        datasets.append(name)
        near = dilate_events(data.artifact_event_mask, config.artifact_dilation_samples)
        if hbr:
            assert isinstance(data, SimulatedRunBenchmark)
            noisy, clean = data.noisy_hbr, data.clean_hbr
            # Keep the same GLM fit with a signed design and positive magnitudes.
            regressors, amplitudes = -data.hbr_hrf_regressors, -data.hbr_hrf_amplitudes
        else:
            noisy, clean = data.noisy_signals, data.clean_signals
            regressors, amplitudes = data.hrf_regressors, data.hrf_amplitudes
        for label, estimate in (
            ("uncorrected", noisy), ("output", output)
        ):
            scores[label].append(SimulationScores.calculate(
                estimate[:, start:], clean[:, start:],
                near[:, start:], regressors[:, start:], amplitudes,
            ))

    def score(keep: np.ndarray) -> dict[str, dict[str, float | None]]:
        return {
            label: pool_scores([values[index] for index in np.flatnonzero(keep)])
            for label, values in scores.items()
        }

    return _grouped_metrics(np.array(datasets), np.array(subjects), score)
