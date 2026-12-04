"""Evaluate a method version on the shared simulated and real-motion benchmark."""

from collections.abc import Iterable
from dataclasses import replace
from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark.detection import detection_samples
from benchmark.evaluation import (
    MotionResult,
    detection_metrics,
    natural_motion_metrics,
    real_motion_metrics,
    semi_simulated_metrics,
    simulated_group_metrics,
    simulated_metrics,
)
from benchmark.inputs import grouped_input_id, input_id
from benchmark.motion import (
    ChromophoreMotionRecording,
    SensorCheckedMotionRecording,
    find_motion_runs,
    load_motion_recording,
)
from benchmark.natural_motion import (
    NaturalMotionRun, find_natural_motion_runs, load_natural_motion,
)
from benchmark.semi_simulated import (
    InjectedResult,
    ResponseDesign,
    detection_designs,
    response_designs,
)
from benchmark.settings import (
    BENCHMARK_V3,
    BenchmarkConfig,
    BenchmarkV2Config,
    BenchmarkV3Config,
    BenchmarkV4Config,
    BenchmarkV5Config,
    BenchmarkV6Config,
    BenchmarkV7Config,
    benchmark_settings,
)
from benchmark.simulated import (
    SensorCheckedSimulatedRun,
    SimulatedBenchmark,
    SimulatedRunBenchmark,
    load_simulated_benchmark,
    simulated_sensor_checks,
)
from benchmark.wavelengths import recording_wavelengths, resting_sources
from datasets import ds007420
from evaluation.streaming import StreamingConfig
from methods.base import Denoiser, Version
from methods.sequence import SequenceVersion
from pipelines.benchmark_outputs import save_natural_motion_outputs, save_outputs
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


def _denoise_injections(
    method: Denoiser,
    recording: ChromophoreMotionRecording,
    designs: Iterable[ResponseDesign],
    benchmark: BenchmarkV4Config,
    description: str,
    signal_seconds: list[float],
    wavelengths: np.ndarray | None,
) -> tuple[tuple[InjectedResult, ...], float]:
    results = []
    seconds = 0.0
    for design in designs:
        hbo, hbr = design.amplitudes[:, :, None] * design.regressors[:, None, :]
        run_input = recording.preprocessed_hbr + hbr, recording.channel_labels
        output, output_hbr, elapsed = _denoise(
            method, recording.preprocessed + hbo, benchmark, description,
            signal_seconds, run_input, wavelengths,
        )
        seconds += elapsed
        results.append(InjectedResult(design, output, output_hbr))
    return tuple(results), seconds


def _evaluate_natural_motion(
    method: Denoiser,
    run: NaturalMotionRun,
    config: BenchmarkV6Config,
    version: Version,
    signal_seconds: list[float],
) -> tuple[MotionResult, float]:
    recording, wavelengths = load_natural_motion(
        run, config, version.denoising.preprocessing
    )
    if not method.requires_wavelengths:
        wavelengths = None
    description = str(run.recording_path)
    output, output_hbr, seconds = _denoise(
        method, recording.preprocessed, config, description, signal_seconds,
        (recording.preprocessed_hbr, recording.channel_labels), wavelengths,
    )
    shape = recording.preprocessed.shape
    injected, recovery_seconds = _denoise_injections(
        method, recording, response_designs(run, shape, config), config,
        description, signal_seconds, wavelengths,
    )
    detected, detection_seconds = _denoise_injections(
        method, recording, detection_designs(run, shape, config), config,
        description, signal_seconds, wavelengths,
    )
    statistics = tuple(
        detection_samples(
            recording, item, output, output_hbr, config.skip_leading_samples
        )
        for item in detected
    )
    return MotionResult(
        run, recording, output, output_hbr, injected, statistics
    ), seconds + recovery_seconds + detection_seconds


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


def check_streaming_version(version: Version) -> None:
    """Reject versions that cannot be evaluated live."""
    if not isinstance(version, SequenceVersion):
        raise ValueError("--lookahead is only supported for sequence versions.")
    if version.channels_per_crop is not None:
        raise ValueError("Live evaluation does not support channel groups.")
    if not version.windowed_inference:
        raise ValueError("Live evaluation requires a model window length.")


def main(
    version: Version, benchmark: BenchmarkConfig = BENCHMARK_V3, *,
    stream: StreamingConfig | None = None,
) -> None:
    """Denoise the benchmark, then write metrics and plot inputs."""
    start = perf_counter()
    if stream is not None:
        check_streaming_version(version)
    method = _load_method(version, benchmark)
    if stream is not None:
        from evaluation.sequence import LoadedSequenceDenoiser

        if not isinstance(method, LoadedSequenceDenoiser):
            raise ValueError("--lookahead requires a sequence denoiser.")
        method.enable_streaming(stream)
    config = benchmark
    if isinstance(config, BenchmarkV6Config) and not isinstance(
        config, BenchmarkV7Config
    ):
        benchmark = config.v5_config()
    simulated, cache_file = load_simulated_benchmark(benchmark)
    # Read the wavelength metadata only when it is needed, using the same
    # recordings without changing the shared benchmark caches or fingerprints.
    rest_sources = (
        resting_sources(benchmark)
        if method.requires_wavelengths and isinstance(benchmark, BenchmarkV3Config)
        and not isinstance(benchmark, BenchmarkV7Config)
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
        if method.requires_wavelengths and isinstance(data, SensorCheckedSimulatedRun):
            wavelengths = data.wavelengths
        elif rest_sources:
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
    motion_wavelengths: list[np.ndarray | None] = []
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
        motion_wavelengths.append(wavelengths)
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
        injected = ()
        if isinstance(benchmark, BenchmarkV4Config):
            assert isinstance(recording, ChromophoreMotionRecording)
            injected, elapsed = _denoise_injections(
                method, recording,
                response_designs(run, recording.preprocessed.shape, benchmark),
                benchmark, str(run.recording_path), injected_signal_seconds,
                wavelengths,
            )
            injected_seconds += elapsed
        real_results.append(MotionResult(
            run, recording, output, output_hbr, injected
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
    detection_signal_seconds: list[float] = []
    detection_seconds = 0.0
    if isinstance(benchmark, BenchmarkV5Config):
        # Run detection after the inherited passes to preserve their method call order.
        for index, wavelengths in enumerate(motion_wavelengths):
            result = real_results[index]
            run, recording = result.run, result.recording
            assert isinstance(recording, ChromophoreMotionRecording)
            injections, elapsed = _denoise_injections(
                method, recording,
                detection_designs(run, recording.preprocessed.shape, benchmark),
                benchmark, str(run.recording_path), detection_signal_seconds,
                wavelengths,
            )
            detection_seconds += elapsed
            real_results[index] = replace(result, detection=tuple(
                detection_samples(
                    recording, injection, result.denoised, result.denoised_hbr,
                    benchmark.skip_leading_samples,
                )
                for injection in injections
            ))
        metrics["detection"] = detection_metrics(real_results)
    natural_results: list[MotionResult] = []
    natural_signal_seconds: list[float] = []
    natural_seconds = 0.0
    benchmark_inputs = {"simulated": cache_file.stem, "real_motion": motion_id}
    if isinstance(config, BenchmarkV6Config):
        natural_config = (
            config.v6_config() if isinstance(config, BenchmarkV7Config) else config
        )
        natural_runs = find_natural_motion_runs(natural_config)
        dataset = NaturalMotionRun.dataset
        benchmark_inputs["natural_motion"] = input_id(
            natural_config, (run.recording_path for run in natural_runs), dataset
        )
        for run in natural_runs:
            result, elapsed = _evaluate_natural_motion(
                method, run, natural_config, version, natural_signal_seconds
            )
            natural_results.append(result)
            natural_seconds += elapsed
        metrics["natural_motion"] = natural_motion_metrics(
            natural_results, natural_config
        )
        if stream is None:
            save_natural_motion_outputs(version, config, natural_results)
    if stream is None:
        save_outputs(
            version, config, groups, denoised, real_results, denoised_hbr
        )
    inference_seconds = (
        simulated_seconds + motion_seconds + injected_seconds + detection_seconds
        + natural_seconds
    )
    signal_seconds = (
        simulated_signal_seconds + motion_signal_seconds
        + injected_signal_seconds + detection_signal_seconds
        + natural_signal_seconds
    )
    signal_count = sum(output.shape[0] for output in denoised)
    lengths = sorted({output.shape[1] for output in denoised})
    extra_timings = (
        {"semi_simulated_inference_seconds": injected_seconds}
        if isinstance(benchmark, BenchmarkV4Config) else {}
    )
    if isinstance(benchmark, BenchmarkV5Config):
        extra_timings["detection_inference_seconds"] = detection_seconds
    if natural_results:
        extra_timings["natural_motion_inference_seconds"] = natural_seconds
    report = {
        "benchmark": config.name,
        "benchmark_settings": benchmark_settings(config),
        "benchmark_inputs": benchmark_inputs,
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
    if natural_results:
        report["dataset"]["natural_motion_runs"] = [
            {
                **vars(result.run),
                "dataset": result.run.dataset,
                "channels": result.recording.channel_labels.size,
                "samples": result.recording.time.size,
                "imu_movement_samples": int(result.recording.movement.sum()),
                "imu_quiet_samples": int(result.recording.quiet.sum()),
            }
            for result in natural_results
        ]
    if isinstance(config, BenchmarkV7Config):
        for result, metadata in zip(
            real_results, report["dataset"]["motion_runs"], strict=True
        ):
            if isinstance(result.recording, SensorCheckedMotionRecording):
                metadata.update(
                    imu_available=result.recording.imu_available,
                    imu_extra_movement_seconds=(
                        result.recording.imu_extra_movement.sum().item()
                        / config.sampling_rate_hz
                    ),
                )
        report["dataset"]["sensor_checks"] = {
            "simulated": simulated_sensor_checks(cache_file),
            "real_motion": {
                ds007420.NAME: {
                    "extra_movement_seconds": sum(
                        run.get("imu_extra_movement_seconds", 0.0)
                        for run in report["dataset"]["motion_runs"]
                    ),
                },
            },
        }
    stage = f"evaluation_{config.name}"
    if stream is not None:
        lookahead = str(stream.lookahead_seconds or 0).removesuffix(".0")
        stage += f"_lookahead{lookahead}"
        if stream.hop_seconds != 1:
            hop = str(stream.hop_seconds).removesuffix(".0")
            stage += f"_hop{hop}"
        report.update(
            lookahead_seconds=stream.lookahead_seconds,
            hop_seconds=stream.hop_seconds,
        )
    write_report(version, stage, report)
    run_summary = f"and {len(real_results)} real-motion runs"
    separator = " "
    if natural_results:
        run_summary = (
            f"{len(real_results)} real-motion runs, "
            f"and {len(natural_results)} natural-motion runs"
        )
        separator = ", "
    print(
        f"Evaluated {version.name} on {config.name}: "
        f"{signal_count} simulated signals{separator}{run_summary}. "
        f"Inference took {inference_seconds:.2f} s on {method.device}."
    )
