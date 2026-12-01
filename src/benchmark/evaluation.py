"""Score simulated signals and real-motion channels by subject and overall."""

from dataclasses import dataclass

import numpy as np

from benchmark.motion import MotionRecording, MotionRun
from benchmark.motion_metrics import motion_indicators, summarize_motion
from benchmark.settings import BenchmarkConfig
from benchmark.simulated import SimulatedBenchmark
from evaluation.metrics import dilate_events, score_simulated


@dataclass(frozen=True)
class MotionResult:
    run: MotionRun
    recording: MotionRecording
    denoised: np.ndarray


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

    return {
        **score(np.ones(len(results), dtype=bool)),
        "per_subject": {
            subject: score(subjects == subject) for subject in config.subjects
        },
    }
