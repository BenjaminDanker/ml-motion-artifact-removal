"""Score simulated signals and real-motion channels by subject and overall."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np

from benchmark.detection import DetectionSamples, detection_scores
from benchmark.motion import (
    ChromophoreMotionRecording,
    MotionRecording,
    MotionRun,
)
from benchmark.motion_metrics import motion_indicators, summarize_motion
from benchmark.natural_motion import NaturalMotionRun
from benchmark.pooled_simulation import SimulationScores, pool_scores
from benchmark.semi_simulated import InjectedResult, amplitude_samples
from benchmark.settings import (
    BenchmarkConfig,
    BenchmarkV2Config,
    BenchmarkV4Config,
    BenchmarkV6Config,
    BenchmarkV7Config,
)
from benchmark.simulated import SimulatedBenchmark, SimulatedGroups, SimulatedRunBenchmark
from evaluation.metrics import dilate_events, score_simulated

ScorePair = dict[str, dict[str, float | None]]


@dataclass(frozen=True)
class MotionResult:
    run: MotionRun | NaturalMotionRun
    recording: MotionRecording
    denoised: np.ndarray
    denoised_hbr: np.ndarray | None = None
    injected: tuple[InjectedResult, ...] = ()
    detection: tuple[DetectionSamples, ...] = ()


def _motion_group(run: MotionRun | NaturalMotionRun) -> str:
    return run.task if isinstance(run, NaturalMotionRun) else run.dataset


def _grouped_metrics(
    datasets: np.ndarray, subjects: np.ndarray,
    score: Callable[[np.ndarray], ScorePair],
    *, per_task: bool = False,
) -> dict[str, object]:
    per_dataset = {}
    per_subject = {}
    for name in np.unique(datasets):
        keep = datasets == name
        per_dataset[name] = score(keep)
        if not per_task:
            per_subject[name] = {
                int(subject): score(keep & (subjects == subject))
                for subject in np.unique(subjects[keep])
            }
    pooled = score(np.ones(datasets.size, dtype=bool))
    if per_task:
        return {**pooled, "per_task": per_dataset}
    return {
        **pooled,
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
        datasets = np.array([_motion_group(result.run) for result in results])
        return _grouped_metrics(
            datasets, subjects, score,
            per_task=isinstance(config, BenchmarkV6Config)
            and not isinstance(config, BenchmarkV7Config),
        )

    return {
        **score(np.ones(len(results), dtype=bool)),
        "per_subject": {
            subject: score(subjects == subject) for subject in config.subjects
        },
    }


def semi_simulated_metrics(
    results: list[MotionResult], config: BenchmarkV4Config,
) -> dict[str, object]:
    """Pool amplitude errors by dataset, subject and overall."""
    start = config.skip_leading_samples
    samples = []
    datasets = []
    subjects = []
    for result in results:
        assert isinstance(result.recording, ChromophoreMotionRecording)
        for injection in result.injected:
            samples.append(amplitude_samples(result.recording, injection, start))
            datasets.append(_motion_group(result.run))
            subjects.append(result.run.subject)

    def score(keep: np.ndarray) -> dict[str, dict[str, float | None]]:
        selected = [
            design for design, include in zip(samples, keep, strict=True)
            if include
        ]
        metrics: dict[str, dict[str, float | None]] = {
            "uncorrected": {}, "output": {},
        }
        for label, values in metrics.items():
            for chromophore in ("hbo", "hbr"):
                errors, true = np.concatenate([
                    design[label][chromophore] for design in selected
                ]).T
                values[f"{chromophore}_amplitude_error_percent"] = (
                    float(100 * np.sqrt(np.mean(errors**2)) / true.mean())
                    if true.size else None
                )
        return metrics

    return _grouped_metrics(
        np.array(datasets), np.array(subjects), score,
        per_task=isinstance(config, BenchmarkV6Config)
        and not isinstance(config, BenchmarkV7Config),
    )


def detection_metrics(
    results: list[MotionResult], *, per_task: bool = False,
) -> dict[str, object]:
    """Pool channel and design t-statistics by dataset and overall."""
    by_dataset: dict[str, list[DetectionSamples]] = {}
    for result in results:
        by_dataset.setdefault(_motion_group(result.run), []).extend(result.detection)

    def score(samples: list[DetectionSamples]) -> dict[str, dict[str, float | None]]:
        metrics: dict[str, dict[str, float | None]] = {"uncorrected": {}, "output": {}}
        for label, values in metrics.items():
            for chromophore in ("hbo", "hbr"):
                positive, negative = np.concatenate([
                    design[label][chromophore] for design in samples
                ], axis=1)
                values.update({
                    f"{chromophore}_{key}": value
                    for key, value in detection_scores(positive, negative).items()
                })
        return metrics

    return {
        **score([design for samples in by_dataset.values() for design in samples]),
        "per_task" if per_task else "per_dataset": {
            name: score(samples) for name, samples in by_dataset.items()
        },
    }


def natural_motion_metrics(
    results: list[MotionResult], config: BenchmarkV6Config,
) -> dict[str, object]:
    """Pool motion, amplitude recovery, and detection overall and by task."""
    motion = real_motion_metrics(results, config)
    recovery = semi_simulated_metrics(results, config)
    detection = detection_metrics(results, per_task=True)

    def merge(*parts: ScorePair) -> ScorePair:
        return {
            label: {
                key: value for part in parts for key, value in part[label].items()
            }
            for label in ("uncorrected", "output")
        }

    reports = motion, recovery, detection
    by_task = [cast(dict[str, ScorePair], report["per_task"]) for report in reports]
    return {
        **merge(*(cast(ScorePair, report) for report in reports)),
        "per_task": {
            task: merge(*(part[task] for part in by_task)) for task in by_task[0]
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
