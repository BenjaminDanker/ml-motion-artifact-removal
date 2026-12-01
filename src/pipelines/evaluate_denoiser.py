"""Evaluate a method version on its prepared test subjects."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics import compute_metrics
from methods.base import Version
from pipelines.prepared_data import load_prepared_data
from pipelines.reporting import write_report
from visualization.plots import plot_denoising_example


def main(version: Version) -> None:
    """Denoise the saved test split and report accuracy and inference times."""
    config = version.evaluation
    pairs, split = load_prepared_data(version)
    method = version.load(config)
    if method.passthrough_samples > config.skip_leading_samples:
        raise ValueError(
            f"{version.name} passes its first {method.passthrough_samples} samples "
            f"through unchanged, but evaluation skips only "
            f"{config.skip_leading_samples}. Raise skip_leading_samples."
        )
    if version.trainable and method.train_subjects != tuple(
        sorted(int(subject) for subject in split.train_subjects)
    ):
        raise ValueError(
            f"The checkpoint at {version.checkpoint_file} was not trained on the "
            f"training subjects of the current split. "
            f"Run `uv run main.py train {version.name}` again."
        )

    noisy_test = pairs.noisy_signals[split.test]
    clean_test = pairs.clean_signals[split.test]
    event_mask = pairs.artifact_event_mask[split.test]
    sampling_rate_hz = float(1 / (pairs.time[1] - pairs.time[0]))
    signal_seconds: list[float] = []
    inference_start = perf_counter()
    denoised = method.denoise(
        noisy_test, sampling_rate_hz, signal_seconds=signal_seconds
    )
    inference_seconds = perf_counter() - inference_start

    metrics = compute_metrics(
        noisy_test, denoised, clean_test, config.skip_leading_samples, event_mask
    )
    np.savez(
        version.denoised_test_file, denoised_signals=denoised, row_indices=split.test
    )

    report = {
        "device": method.device,
        "dataset": split.subset_sizes(pairs.time.size),
        "checkpoint_path": str(version.checkpoint_file) if version.trainable else None,
        "metrics": metrics,
        "timings": {
            "inference_seconds": inference_seconds,
            "inference_seconds_per_signal": signal_seconds,
        },
    }
    write_report(version, "evaluation", report)

    figure = plot_denoising_example(
        pairs.time,
        noisy_test[0],
        denoised[0],
        clean_test[0],
        event_mask[0],
        version.family.upper(),
    )
    figure.savefig(version.results_dir / "example_denoising.png", dpi=150)

    print(
        f"{split.test_subjects.size} held-out test subjects "
        f"({split.test.size} signals) | "
        f"RMSE {metrics['noisy_rmse_m_mm']:.3e} noisy, "
        f"{metrics['denoised_rmse_m_mm']:.3e} denoised (M·mm). "
        f"Inference took {inference_seconds:.2f} s on {method.device}."
    )
    if config.show_plots:
        plt.show()
    else:
        plt.close(figure)
