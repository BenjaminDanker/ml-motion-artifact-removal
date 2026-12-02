"""Evaluate a method version on the shared simulated and real-motion benchmark."""

from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark.evaluation import (
    MotionResult,
    real_motion_metrics,
    semi_simulated_metrics,
    simulated_group_metrics,
    simulated_metrics,
)
from benchmark.inputs import grouped_input_id, input_id
from benchmark.motion import (
    ChromophoreMotionRecording,
    find_motion_runs,
    load_motion_recording,
)
from benchmark.semi_simulated import InjectedResult, response_designs
from benchmark.settings import (
    BENCHMARK_V3,
    BenchmarkConfig,
    BenchmarkV2Config,
    BenchmarkV3Config,
    BenchmarkV4Config,
    benchmark_settings,
)
from benchmark.simulated import (
    SimulatedBenchmark,
    SimulatedRunBenchmark,
    load_simulated_benchmark,
)
from benchmark.wavelengths import recording_wavelengths, resting_sources
from datasets import ds007420
from methods.base import Denoiser, Version
from pipelines.benchmark_outputs import save_outputs
from pipelines.prepared_data import check_prepared_split, load_prepared_data
from pipelines.reporting import write_report
from training.splits import SignalSplit


def _denoise(
    method: Denoiser,
    signals: np.ndarray,
    config: BenchmarkConfig,
    description: str,
    signal_seconds: list[float],
    run_input: tuple[np.ndarray, np.ndarray] | None = None,
    wavelengths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    rate = config.sampling_rate_hz
    minimum = max(method.minimum_samples(rate), config.skip_leading_samples + 2)
    if signals.shape[1] < minimum:
        raise ValueError(f"{description} needs at least {minimum} samples.")
    method_input = signals.copy()
    if run_input is None:
        start = perf_counter()
        output = method.denoise(method_input, rate, signal_seconds=signal_seconds)
        output_hbr = None
    else:
        hbr, channel_labels = (array.copy() for array in run_input)
        metadata = {"wavelengths": wavelengths} if wavelengths is not None else {}
        start = perf_counter()
        output, output_hbr = method.denoise_run(
            method_input, hbr, channel_labels, rate,
            signal_seconds=signal_seconds, **metadata,
        )
    elapsed = perf_counter() - start
    if output.shape != signals.shape or not np.isfinite(output).all():
        raise ValueError(f"Expected finite output matching {description}.")
    if output_hbr is not None and (
        output_hbr.shape != signals.shape or not np.isfinite(output_hbr).all()
    ):
        raise ValueError(f"Expected finite HbR output matching {description}.")
    return output, output_hbr, elapsed


def _load_method(version: Version, benchmark: BenchmarkConfig) -> Denoiser:
    if version.requires_hbr and not isinstance(benchmark, BenchmarkV3Config):
        raise ValueError(
            f"{version.name} requires HbR, which {benchmark.name} does not provide. "
            "Use --benchmark benchmark_v3."
        )
    split = None
    if version.uses_checkpoint:
        _, split = load_prepared_data(version)
        check_prepared_split(version, split, benchmark)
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
    matches = True
    if isinstance(split, SignalSplit):
        matches = method.train_subjects == tuple(sorted(map(int, split.train_subjects)))
    elif split is not None:
        matches = method.train_subjects_by_dataset == {
            name: tuple(sorted(map(int, subset.train_subjects)))
            for name, subset in split.items()
        }
    if not matches:
        raise ValueError(
            f"The checkpoint at {version.checkpoint_file} was not trained on the "
            f"training subjects of the current split. "
            f"Run `uv run main.py train {version.checkpoint_version}` again."
        )
    return method


def main(version: Version, benchmark: BenchmarkConfig = BENCHMARK_V3) -> None:
    """Denoise the benchmark, then write metrics and plot inputs."""
    start = perf_counter()
    method = _load_method(version, benchmark)
    simulated, cache_file = load_simulated_benchmark(benchmark)
    # Read the wavelength metadata only when it is needed, using the same
    # recordings without changing the shared benchmark caches or fingerprints.
    rest_sources = (
        resting_sources(benchmark)
        if method.requires_wavelengths and isinstance(benchmark, BenchmarkV3Config)
        else {}
    )
    groups = (
        [(ds007420.NAME, simulated)]
        if isinstance(simulated, SimulatedBenchmark) else simulated
    )
    sources = find_motion_runs(benchmark)
    motion_paths: dict[str, list[Path]] = {}
    for run in sources:
        motion_paths.setdefault(run.dataset, []).extend(
            (run.recording_path, run.events_path)
        )
    if isinstance(benchmark, BenchmarkV2Config):
        motion_id = grouped_input_id(benchmark, motion_paths)
    else:
        motion_id = input_id(benchmark, motion_paths[ds007420.NAME])

    simulated_signal_seconds: list[float] = []
    denoised = []
    denoised_hbr: dict[int, np.ndarray] = {}
    simulated_seconds = 0.0
    for index, (dataset, data) in enumerate(groups):
        wavelengths = None
        if rest_sources:
            path = rest_sources[dataset, data.subject_numbers[0], data.run_numbers[0]]
            wavelengths = recording_wavelengths(dataset, path)
        output, output_hbr, elapsed = _denoise(
            method, data.noisy_signals, benchmark,
            f"The {dataset} simulated benchmark", simulated_signal_seconds,
            (data.noisy_hbr, data.channel_labels)
            if isinstance(data, SimulatedRunBenchmark) else None,
            wavelengths,
        )
        denoised.append(output)
        if output_hbr is not None:
            denoised_hbr[index] = output_hbr
        simulated_seconds += elapsed
    real_results: list[MotionResult] = []
    motion_signal_seconds: list[float] = []
    motion_seconds = 0.0
    injected_signal_seconds: list[float] = []
    injected_seconds = 0.0
    for run in sources:
        recording = load_motion_recording(
            run, benchmark, version.denoising.preprocessing
        )
        wavelengths = (
            recording_wavelengths(run.dataset, run.recording_path)
            if method.requires_wavelengths else None
        )
        output, output_hbr, elapsed = _denoise(
            method,
            recording.preprocessed,
            benchmark,
            str(run.recording_path),
            motion_signal_seconds,
            (recording.preprocessed_hbr, recording.channel_labels)
            if isinstance(recording, ChromophoreMotionRecording) else None,
            wavelengths,
        )
        motion_seconds += elapsed
        injected = []
        if isinstance(benchmark, BenchmarkV4Config):
            assert isinstance(recording, ChromophoreMotionRecording)
            shape = recording.preprocessed.shape
            for design in response_designs(run, shape, benchmark):
                hbo, hbr = (
                    design.amplitudes[:, :, None] * design.regressors[:, None, :]
                )
                run_input = (
                    recording.preprocessed_hbr + hbr, recording.channel_labels,
                )
                injected_hbo, injected_hbr, elapsed = _denoise(
                    method, recording.preprocessed + hbo, benchmark,
                    str(run.recording_path), injected_signal_seconds,
                    run_input, wavelengths,
                )
                injected_seconds += elapsed
                injected.append(InjectedResult(
                    design, injected_hbo, injected_hbr
                ))
        real_results.append(MotionResult(
            run, recording, output, output_hbr, tuple(injected)
        ))

    if isinstance(benchmark, BenchmarkV2Config):
        simulated_scores = simulated_group_metrics(groups, denoised, benchmark)
    else:
        simulated_scores = simulated_metrics(groups[0][1], denoised[0], benchmark)
    metrics = {
        "simulated": simulated_scores,
        "real_motion": real_motion_metrics(real_results, benchmark),
    }
    if denoised_hbr and isinstance(benchmark, BenchmarkV2Config):
        metrics["simulated_hbr"] = simulated_group_metrics(
            [groups[index] for index in denoised_hbr],
            list(denoised_hbr.values()), benchmark, hbr=True,
        )
    if isinstance(benchmark, BenchmarkV4Config):
        metrics["semi_simulated"] = semi_simulated_metrics(
            real_results, benchmark
        )
    save_outputs(version, benchmark, groups, denoised, real_results, denoised_hbr)
    inference_seconds = simulated_seconds + motion_seconds + injected_seconds
    signal_seconds = (
        simulated_signal_seconds + motion_signal_seconds
        + injected_signal_seconds
    )
    signal_count = sum(output.shape[0] for output in denoised)
    lengths = sorted({output.shape[1] for output in denoised})
    extra_timings = (
        {"semi_simulated_inference_seconds": injected_seconds}
        if isinstance(benchmark, BenchmarkV4Config) else {}
    )
    report = {
        "benchmark": benchmark.name,
        "benchmark_settings": benchmark_settings(benchmark),
        "benchmark_inputs": {"simulated": cache_file.stem, "real_motion": motion_id},
        "device": method.device,
        "checkpoint_path": (
            str(version.checkpoint_file) if version.uses_checkpoint else None
        ),
        "dataset": {
            "simulated_cache_file": str(cache_file),
            "simulated_signals": signal_count,
            "simulated_samples_per_signal": (
                lengths[0] if len(lengths) == 1 else lengths
            ),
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
            **extra_timings,
            "pipeline_seconds": perf_counter() - start,
        },
    }
    write_report(version, f"evaluation_{benchmark.name}", report)
    print(
        f"Evaluated {version.name} on {benchmark.name}: "
        f"{signal_count} simulated signals and "
        f"{len(real_results)} real-motion runs. "
        f"Inference took {inference_seconds:.2f} s on {method.device}."
    )
