"""Save benchmark predictions and plot one example from each part."""

import matplotlib.pyplot as plt
import numpy as np

from benchmark.evaluation import MotionResult
from benchmark.settings import BenchmarkConfig
from benchmark.simulated import SimulatedBenchmark
from methods.base import Version
from visualization.plots import plot_denoising_example, plot_motion_example


def save_outputs(
    version: Version,
    config: BenchmarkConfig,
    simulated: SimulatedBenchmark,
    denoised: np.ndarray,
    motion: list[MotionResult],
) -> None:
    """Save aligned plot inputs and the two benchmark figures."""
    version.processed_dir.mkdir(parents=True, exist_ok=True)
    version.results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        version.denoised_benchmark_file,
        benchmark=config.name,
        sampling_rate_hz=config.sampling_rate_hz,
        denoised_signals=denoised,
        **vars(simulated),
    )

    motion_arrays = {}
    for index, result in enumerate(motion):
        for key, values in vars(result.recording).items():
            motion_arrays[f"run_{index}_{key}"] = values
        motion_arrays[f"run_{index}_denoised"] = result.denoised
    np.savez_compressed(
        version.denoised_motion_file,
        benchmark=config.name,
        sampling_rate_hz=config.sampling_rate_hz,
        subject_numbers=[result.run.subject for result in motion],
        run_numbers=[result.run.run for result in motion],
        recording_paths=[str(result.run.recording_path) for result in motion],
        **motion_arrays,
    )

    row = int(np.argmax(simulated.artifact_event_mask.any(axis=1)))
    example = plot_denoising_example(
        simulated.time,
        simulated.noisy_signals[row],
        denoised[row],
        simulated.clean_signals[row],
        simulated.artifact_event_mask[row],
        version.family.upper(),
    )
    example.savefig(version.results_dir / "example_denoising.png", dpi=150)

    result = max(
        motion, key=lambda item: np.abs(np.diff(item.recording.reference)).max()
    )
    recording = result.recording
    channel = int(np.argmax(np.abs(np.diff(recording.reference)).max(axis=1)))
    subject, run = result.run.subject, result.run.run
    label = recording.channel_labels[channel]
    real_example = plot_motion_example(
        recording.time,
        recording.reference[channel],
        result.denoised[channel],
        recording.movement,
        f"Subject {subject}, run {run}, channel {label}",
        version.family.upper(),
    )
    real_example.savefig(version.results_dir / "example_real_motion.png", dpi=150)
    if version.evaluation.show_plots:
        plt.show()
    else:
        plt.close(example)
        plt.close(real_example)
