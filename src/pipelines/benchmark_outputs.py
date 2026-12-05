"""Save benchmark predictions and plot one example from each part."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from benchmark.evaluation import MotionResult
from benchmark.natural_motion import NaturalMotionRun
from benchmark.settings import BenchmarkConfig, BenchmarkV2Config, BenchmarkV6Config
from benchmark.simulated import SimulatedGroups, simulation_group_arrays
from evaluation.baseline import align_baseline, premotion_window
from methods.base import Version
from visualization.plots import plot_denoising_example, plot_motion_example


MotionPlotRun = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]
MotionPlotTrace = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]


def save_outputs(
    version: Version,
    config: BenchmarkConfig,
    groups: SimulatedGroups,
    denoised: list[np.ndarray],
    motion: list[MotionResult],
    denoised_hbr: dict[int, np.ndarray],
) -> None:
    """Save predictions, injected designs, and the two benchmark figures."""
    version.processed_dir.mkdir(parents=True, exist_ok=True)
    version.results_dir.mkdir(parents=True, exist_ok=True)
    simulated_file = version.denoised_benchmark_file
    motion_file = version.denoised_motion_file
    multi_dataset = isinstance(config, BenchmarkV2Config)
    motion_metadata = {}
    if multi_dataset:
        simulated_file = version.processed_dir / f"denoised_{config.name}.npz"
        motion_file = version.processed_dir / f"denoised_motion_{config.name}.npz"
        motion_metadata["datasets"] = [result.run.dataset for result in motion]
        arrays = simulation_group_arrays(groups)
        arrays.update({
            f"run_{index}_denoised_signals": output
            for index, output in enumerate(denoised)
        })
        arrays.update({
            f"run_{index}_denoised_hbr": output
            for index, output in denoised_hbr.items()
        })
    else:
        arrays = {**vars(groups[0][1]), "denoised_signals": denoised[0]}
    np.savez_compressed(
        simulated_file, benchmark=config.name,
        sampling_rate_hz=config.sampling_rate_hz, **arrays,
    )

    np.savez_compressed(
        motion_file,
        benchmark=config.name,
        sampling_rate_hz=config.sampling_rate_hz,
        subject_numbers=[result.run.subject for result in motion],
        run_numbers=[result.run.run for result in motion],
        recording_paths=[str(result.run.recording_path) for result in motion],
        **motion_metadata,
        **_motion_arrays(motion),
    )

    group = next(
        (
            index for index, (_, data) in enumerate(groups)
            if data.artifact_event_mask.any()
        ),
        0,
    )
    _, simulated = groups[group]
    row = int(np.argmax(simulated.artifact_event_mask.any(axis=1)))
    example = plot_denoising_example(
        simulated.time,
        simulated.noisy_signals[row],
        denoised[group][row],
        simulated.clean_signals[row],
        simulated.artifact_event_mask[row],
        version.family.upper(),
    )
    example.savefig(
        version.results_dir / f"example_denoising_{config.name}.png", dpi=150
    )

    result = max(
        motion, key=lambda item: np.abs(np.diff(item.recording.reference)).max()
    )
    recording = result.recording
    channel = int(np.argmax(np.abs(np.diff(recording.reference)).max(axis=1)))
    subject, run = result.run.subject, result.run.run
    label = recording.channel_labels[channel]
    location = f"Subject {subject}, run {run}, channel {label}"
    if multi_dataset:
        location = f"{result.run.dataset} · {location}"
    real_example = plot_motion_example(
        recording.time,
        recording.reference[channel],
        result.denoised[channel],
        recording.movement,
        location,
        version.family.upper(),
    )
    real_example.savefig(
        version.results_dir / f"example_real_motion_{config.name}.png", dpi=150
    )
    if config.name == "benchmark_v7":
        save_simulated_baseline_example(
            version.results_dir, version.family.upper(), config.skip_leading_samples,
            simulated.time, simulated.noisy_signals[row], denoised[group][row],
            simulated.clean_signals[row], simulated.artifact_event_mask[row],
        )
        save_real_baseline_example(
            version.results_dir, version.family.upper(), config.skip_leading_samples,
            (recording.time, recording.reference[channel], result.denoised[channel],
             recording.movement, location),
            (
                (item.recording.time, item.recording.reference, item.denoised,
                 item.recording.movement, item.recording.channel_labels,
                 f"{item.run.dataset} · Subject {item.run.subject}, run {item.run.run}")
                for item in motion
            ),
        )
    if version.evaluation.show_plots:
        plt.show()
    else:
        plt.close(example)
        plt.close(real_example)


def save_simulated_baseline_example(
    directory: Path, label: str, skip: int, time: np.ndarray, noisy: np.ndarray,
    prediction: np.ndarray, clean: np.ndarray, events: np.ndarray,
) -> None:
    aligned, status, window = _example_alignment(time, noisy, prediction, events, skip)
    figure = plot_denoising_example(time, noisy, aligned, clean, events, label)
    _finish_baseline_plot(
        figure, directory / "example_denoising_benchmark_v7_baseline_aligned.png",
        time, window, status, "noisy input",
    )


def save_real_baseline_example(
    directory: Path, label: str, skip: int, original: MotionPlotTrace,
    runs: Iterable[MotionPlotRun],
) -> None:
    time, reference, prediction, movement, location = original
    aligned, status, window = _example_alignment(time, reference, prediction, movement, skip)
    if window is None:
        alternate = _alternate_motion_trace(runs, skip)
        if alternate is not None:
            time, reference, prediction, movement, location = alternate
            aligned, status, window = _example_alignment(time, reference, prediction, movement, skip)
            status = f"{status} · alternate real-motion example"
    figure = plot_motion_example(
        time, reference, prediction, movement, location, label,
        baseline_aligned=aligned if window is not None else None,
    )
    _finish_baseline_plot(
        figure, directory / "example_real_motion_benchmark_v7_baseline_aligned.png",
        time, window, status, "low-pass reference",
    )


def _alternate_motion_trace(
    runs: Iterable[MotionPlotRun], skip: int,
) -> MotionPlotTrace | None:
    """Choose the largest reference change among channels with eligible baselines."""
    best = None
    best_change = -np.inf
    for time, reference, prediction, movement, channels, location in runs:
        window = premotion_window(time, movement, start=skip)
        if window is None:
            continue
        _, _, valid = align_baseline(reference, prediction, window)
        if not valid.any():
            continue
        changes = np.where(valid, np.abs(np.diff(reference, axis=-1)).max(axis=-1), -np.inf)
        channel = int(np.argmax(changes))
        if changes[channel] > best_change:
            best_change = changes[channel]
            best = (
                time, reference[channel], prediction[channel], movement,
                f"{location}, channel {channels[channel]}",
            )
    return best


def _finish_baseline_plot(
    figure: Figure, path: Path, time: np.ndarray, window: slice | None, status: str, anchor: str,
) -> None:
    figure.suptitle(status)
    if window is not None:
        figure.axes[0].axvspan(
            time[window.start], time[window.stop - 1], color="tab:green",
            alpha=0.14, label=f"Baseline window ({anchor})",
        )
        figure.axes[0].legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _example_alignment(
    time: np.ndarray, reference: np.ndarray, prediction: np.ndarray,
    movement: np.ndarray, skip: int,
) -> tuple[np.ndarray, str, slice | None]:
    window = premotion_window(time, movement, start=skip)
    if window is None:
        return prediction, "Baseline skipped · no usable pre-motion window", None
    aligned, offset, valid = align_baseline(reference, prediction, window)
    if not valid:
        return prediction, "Baseline skipped · unstable reference window", None
    return aligned, f"Baseline aligned · applied shift {-offset:+.2e} M·mm", window


def _motion_arrays(motion: list[MotionResult]) -> dict[str, np.ndarray]:
    motion_arrays = {}
    for index, result in enumerate(motion):
        imu = isinstance(result.run, NaturalMotionRun)
        for key, values in vars(result.recording).items():
            if imu and key in ("movement", "quiet"):
                key = f"imu_{key}"
            motion_arrays[f"run_{index}_{key}"] = values
        motion_arrays[f"run_{index}_denoised"] = result.denoised
        if result.denoised_hbr is not None:
            motion_arrays[f"run_{index}_denoised_hbr"] = result.denoised_hbr
        for number, injection in enumerate(result.injected):
            prefix = f"run_{index}_injection_{number}"
            for key, values in vars(injection.design).items():
                motion_arrays[f"{prefix}_{key}"] = values
            motion_arrays[f"{prefix}_denoised"] = injection.denoised
            if injection.denoised_hbr is not None:
                hbr_key = f"{prefix}_denoised_hbr"
                motion_arrays[hbr_key] = injection.denoised_hbr
        for number, statistics in enumerate(result.detection):
            prefix = f"run_{index}_detection_{number}"
            for label, chromophores in statistics.items():
                for chromophore, (positive, negative) in chromophores.items():
                    if positive.size:
                        key = f"{prefix}_{label}_{chromophore}"
                        motion_arrays[f"{key}_positive_t_statistics"] = positive
                        motion_arrays[f"{key}_negative_t_statistics"] = negative
    return motion_arrays


def save_natural_motion_outputs(
    version: Version, config: BenchmarkV6Config, results: list[MotionResult],
) -> None:
    """Save IMU masks, response designs and detection t-statistics."""
    tasks = []
    for result in results:
        assert isinstance(result.run, NaturalMotionRun)
        tasks.append(result.run.task)
    version.processed_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for result in results:
        assert isinstance(result.run, NaturalMotionRun)
        tasks.append(result.run.task)
    np.savez_compressed(
        version.processed_dir / f"denoised_natural_motion_{config.name}.npz",
        benchmark=config.name,
        sampling_rate_hz=config.sampling_rate_hz,
        skip_leading_samples=config.skip_leading_samples,
        subject_numbers=[result.run.subject for result in results],
        run_numbers=[result.run.run for result in results],
        recording_paths=[str(result.run.recording_path) for result in results],
        tasks=tasks,
        **_motion_arrays(results),
    )
