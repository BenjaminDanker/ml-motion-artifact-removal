"""Evaluate a method version on the shared simulated and real-motion benchmark."""

from dataclasses import asdict
from math import isclose
from time import perf_counter

import numpy as np

from benchmark.evaluation import (
    MotionResult,
    real_motion_metrics,
    simulated_metrics,
)
from benchmark.inputs import input_id
from benchmark.motion import find_motion_runs, load_motion_recording
from benchmark.settings import BENCHMARK_V1, BenchmarkConfig
from benchmark.simulated import load_simulated_benchmark
from methods.base import Denoiser, Version
from pipelines.benchmark_outputs import save_outputs
from pipelines.prepared_data import load_prepared_data
from pipelines.reporting import write_report


def _denoise(
    method: Denoiser,
    signals: np.ndarray,
    config: BenchmarkConfig,
    description: str,
    signal_seconds: list[float],
) -> tuple[np.ndarray, float]:
    rate = config.sampling_rate_hz
    minimum = max(method.minimum_samples(rate), config.skip_leading_samples + 2)
    if signals.shape[1] < minimum:
        raise ValueError(f"{description} needs at least {minimum} samples.")
    method_input = signals.copy()
    start = perf_counter()
    output = method.denoise(method_input, rate, signal_seconds=signal_seconds)
    elapsed = perf_counter() - start
    if output.shape != signals.shape or not np.isfinite(output).all():
        raise ValueError(f"Expected finite output matching {description}.")
    return output, elapsed


def _load_method(version: Version, benchmark: BenchmarkConfig) -> Denoiser:
    split = None
    if version.trainable:
        _, split = load_prepared_data(version)
        benchmark.check_split(
            version.preparation.paths.raw_data_dir,
            (*split.train_subjects, *split.validation_subjects),
        )
    method = version.load(version.evaluation)
    rate = benchmark.sampling_rate_hz
    checkpoint_rate = method.sampling_rate_hz
    if checkpoint_rate is not None and not isclose(rate, checkpoint_rate):
        raise ValueError(
            f"{version.name} checkpoint expects {checkpoint_rate:.9g} Hz, "
            f"but {benchmark.name} uses {rate:.9g} Hz."
        )
    if not method.supports_sampling_rate(rate):
        raise ValueError(
            f"{version.name} cannot use the {benchmark.name} rate of {rate:g} Hz."
        )
    if method.passthrough_samples > benchmark.skip_leading_samples:
        raise ValueError(
            f"{version.name} passes its first {method.passthrough_samples} samples "
            f"through unchanged, but {benchmark.name} skips only "
            f"{benchmark.skip_leading_samples} (skip_leading_samples)."
        )
    if split is not None and method.train_subjects != tuple(
        sorted(map(int, split.train_subjects))
    ):
        raise ValueError(
            f"The checkpoint at {version.checkpoint_file} was not trained on the "
            f"training subjects of the current split. "
            f"Run `uv run main.py train {version.name}` again."
        )
    return method


def main(version: Version, benchmark: BenchmarkConfig = BENCHMARK_V1) -> None:
    """Denoise the benchmark, then write metrics and plot inputs."""
    start = perf_counter()
    method = _load_method(version, benchmark)
    simulated, cache_file = load_simulated_benchmark(benchmark)
    sources = find_motion_runs(benchmark)
    motion_id = input_id(
        benchmark,
        (path for run in sources for path in (run.recording_path, run.events_path)),
    )

    simulated_signal_seconds: list[float] = []
    denoised, simulated_seconds = _denoise(
        method,
        simulated.noisy_signals,
        benchmark,
        "The simulated benchmark",
        simulated_signal_seconds,
    )
    real_results: list[MotionResult] = []
    motion_signal_seconds: list[float] = []
    motion_seconds = 0.0
    for run in sources:
        recording = load_motion_recording(
            run, benchmark, version.denoising.preprocessing
        )
        output, elapsed = _denoise(
            method,
            recording.preprocessed,
            benchmark,
            str(run.recording_path),
            motion_signal_seconds,
        )
        motion_seconds += elapsed
        real_results.append(MotionResult(run, recording, output))

    metrics = {
        "simulated": simulated_metrics(simulated, denoised, benchmark),
        "real_motion": real_motion_metrics(real_results, benchmark),
    }
    save_outputs(version, benchmark, simulated, denoised, real_results)
    inference_seconds = simulated_seconds + motion_seconds
    signal_seconds = simulated_signal_seconds + motion_signal_seconds
    report = {
        "benchmark": benchmark.name,
        "benchmark_settings": asdict(benchmark),
        "benchmark_inputs": {"simulated": cache_file.stem, "real_motion": motion_id},
        "device": method.device,
        "checkpoint_path": str(version.checkpoint_file) if version.trainable else None,
        "dataset": {
            "simulated_cache_file": str(cache_file),
            "simulated_signals": denoised.shape[0],
            "simulated_samples_per_signal": denoised.shape[1],
            "motion_runs": [
                {
                    **vars(result.run),
                    "channels": result.recording.channel_labels.size,
                    "samples": result.recording.time.size,
                }
                for result in real_results
            ],
        },
        "metrics": metrics,
        "timings": {
            "inference_seconds": inference_seconds,
            "inference_seconds_per_signal": signal_seconds,
            "simulated_inference_seconds": simulated_seconds,
            "real_motion_inference_seconds": motion_seconds,
            "pipeline_seconds": perf_counter() - start,
        },
    }
    write_report(version, "evaluation", report)
    print(
        f"Evaluated {version.name} on {benchmark.name}: "
        f"{denoised.shape[0]} simulated signals and "
        f"{len(real_results)} real-motion runs. "
        f"Inference took {inference_seconds:.2f} s on {method.device}."
    )
