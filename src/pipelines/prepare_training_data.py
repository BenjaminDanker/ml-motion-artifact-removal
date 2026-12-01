"""Prepare paired clean and noisy HbO signals from resting-state SNIRF runs."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from benchmark.settings import BENCHMARK_V1, BenchmarkConfig
from methods.base import Version
from pipelines.reporting import write_report
from preprocessing.dataset_loading import load_resting_state_runs
from preprocessing.hbo_cache import load_hbo_cache, save_hbo_cache
from simulation.hrf import simulate_hrf
from simulation.motion_artifacts import simulate_motion_artifacts
from simulation.training_pairs import build_training_pairs, save_training_pairs
from training.splits import save_split, split_signals
from visualization.plots import plot_example_run


def main(version: Version, benchmark: BenchmarkConfig = BENCHMARK_V1) -> None:
    """Prepare training pairs and a subject split for this version."""
    start = perf_counter()
    config = version.preparation
    preprocessing = config.preprocessing
    cache_file = config.hbo_cache_file
    conversion_seconds: dict[tuple[int, int], float] = {}
    use_cache = not config.rerun_preprocessing and cache_file.is_file()
    if use_cache:
        runs = load_hbo_cache(cache_file)
    else:
        runs = load_resting_state_runs(
            config.paths.raw_data_dir,
            preprocessing,
            conversion_seconds=conversion_seconds,
        )
        save_hbo_cache(cache_file, runs)
    preprocessing_seconds = perf_counter() - start

    subject_numbers = np.repeat(
        [run.subject_number for run in runs], [run.hbo.shape[1] for run in runs]
    )
    split = split_signals(
        subject_numbers,
        config.split.train_fraction,
        config.split.val_fraction,
        config.split.random_seed,
    )
    benchmark.check_split(
        config.paths.raw_data_dir, (*split.train_subjects, *split.validation_subjects)
    )

    time = runs[0].time
    sampling_rate = 1 / time[1]
    hrf = simulate_hrf(time.size, sampling_rate, config.hrf)
    rng = np.random.default_rng(config.random_seed)
    simulations = [
        simulate_motion_artifacts(time, run.hbo.shape[1], config.artifacts, rng)
        for run in runs
    ]
    pairs = build_training_pairs(runs, hrf, simulations)
    save_training_pairs(pairs, version.training_pairs_file)
    save_split(split, version.data_split_file)

    version.results_dir.mkdir(parents=True, exist_ok=True)
    example = runs[0]
    figure = plot_example_run(
        time,
        example.hbo[:, 0],
        hrf,
        pairs.clean_signals[0],
        pairs.noisy_signals[0],
        pairs.artifact_event_mask[0],
        example.subject_number,
        example.run_number,
    )
    figure.savefig(version.results_dir / "example_simulated_run.png", dpi=150)
    pipeline_seconds = perf_counter() - start
    report = {
        "benchmark": benchmark.name,
        "source": "cache" if use_cache else "snirf",
        "hbo_cache_file": str(cache_file),
        "runs": [
            {
                "subject_number": run.subject_number,
                "run_number": run.run_number,
                "channels_kept": run.hbo.shape[1],
                "conversion_seconds": conversion_seconds.get(
                    (run.subject_number, run.run_number)
                ),
            }
            for run in runs
        ],
        "run_count": len(runs),
        "sampling_rate_hz": sampling_rate,
        "duration_seconds": float(time[-1]),
        "samples_per_signal": time.size,
        "timings": {
            "preprocessing_seconds": preprocessing_seconds,
            "pipeline_seconds": pipeline_seconds,
        },
    }
    write_report(version, "preparation", report)
    print(
        f"Prepared {pairs.clean_signals.shape[0]} signals from {len(runs)} runs "
        f"at {sampling_rate:.3f} Hz over {time[-1]:.2f} s in {pipeline_seconds:.2f} s "
        f"({preprocessing_seconds:.2f} s for {report['source']} preprocessing)."
    )
    if config.show_plots:
        plt.show()
    else:
        plt.close(figure)
