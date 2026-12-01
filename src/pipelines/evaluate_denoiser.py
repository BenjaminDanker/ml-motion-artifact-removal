"""Evaluate the trained LSTM denoiser on held-out test subjects."""

import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from config import EvaluationConfig
from evaluation.inference import denoise_signals
from evaluation.metrics import compute_metrics
from model.checkpoint import load_checkpoint, restore_denoiser
from simulation.training_pairs import load_training_pairs
from training.device import select_device
from training.splits import load_split
from visualization.plots import plot_denoising_example


def main(config: EvaluationConfig = EvaluationConfig()) -> None:
    """Denoise the saved test split and report accuracy and inference times."""
    for path, description, stage in (
        (config.training_pairs_file, "Training pairs", "prepare"),
        (config.data_split_file, "Data split", "train"),
        (config.model_file, "Checkpoint", "train"),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{description} file is missing at {path}. "
                f"Run `uv run main.py {stage}` to create it."
            )

    pairs = load_training_pairs(config.training_pairs_file)
    split = load_split(config.data_split_file)
    if not np.array_equal(split.signal_subjects, pairs.subject_numbers):
        raise ValueError(
            f"The training pairs at {config.training_pairs_file} changed after the split "
            "was made, so its rows no longer match. Run `uv run main.py train` again."
        )
    device = select_device(config.device)
    checkpoint = load_checkpoint(config.model_file, device)
    model, normalizer, window_size = restore_denoiser(checkpoint, device)

    noisy_test = pairs.noisy_signals[split.test]
    clean_test = pairs.clean_signals[split.test]
    event_mask = pairs.artifact_event_mask[split.test]
    signal_seconds: list[float] = []
    inference_start = perf_counter()
    denoised_scaled = denoise_signals(
        model,
        normalizer.transform(noisy_test),
        window_size,
        config.inference_batch_size,
        device,
        signal_seconds=signal_seconds,
    )
    denoised = normalizer.inverse_transform(denoised_scaled)
    prefix = window_size - 1
    denoised[:, :prefix] = noisy_test[:, :prefix]
    inference_seconds = perf_counter() - inference_start

    metrics = compute_metrics(noisy_test, denoised, clean_test, window_size, event_mask)
    config.denoised_test_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        config.denoised_test_file, denoised_signals=denoised, row_indices=split.test
    )

    report = {
        "device": str(device),
        "dataset": split.subset_sizes(pairs.time.size),
        "checkpoint_path": str(config.model_file),
        "metrics": metrics,
        "timings": {
            "inference_seconds": inference_seconds,
            "inference_seconds_per_signal": signal_seconds,
        },
    }
    config.results_dir.mkdir(parents=True, exist_ok=True)
    (config.results_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    figure = plot_denoising_example(
        pairs.time, noisy_test[0], denoised[0], clean_test[0], event_mask[0]
    )
    figure.savefig(config.results_dir / "example_denoising.png", dpi=150)

    print(
        f"{split.test_subjects.size} held-out test subjects "
        f"({split.test.size} signals) | "
        f"RMSE {metrics['noisy_rmse_m_mm']:.3e} noisy, "
        f"{metrics['denoised_rmse_m_mm']:.3e} denoised (M·mm). "
        f"Inference took {inference_seconds:.2f} s on {device}."
    )
    if config.show_plots:
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    main()
