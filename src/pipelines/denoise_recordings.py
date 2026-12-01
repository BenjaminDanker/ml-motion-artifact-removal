"""Run the trained LSTM denoiser on whole SNIRF recordings."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from config import DenoisingConfig
from evaluation.inference import denoise_signals
from model.checkpoint import load_checkpoint, restore_denoiser
from preprocessing.hbo_conversion import (
    RecordingTooShortError,
    convert_recording_to_hbo,
)
from preprocessing.resampling import interpolate_hbo, uniform_time_grid
from training.device import select_device
from visualization.plots import plot_recording_denoising


def _find_recordings(paths: Sequence[Path]) -> list[Path]:
    recordings: dict[Path, Path] = {}
    for path in paths:
        candidates = sorted(path.rglob("*.snirf")) if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.suffix.lower() == ".snirf" and candidate.is_file():
                recordings.setdefault(candidate.resolve(), candidate)
    if not recordings:
        inputs = ", ".join(map(str, paths)) or "the supplied paths"
        raise FileNotFoundError(f"No SNIRF files found in {inputs}.")
    return list(recordings.values())


def main(paths: Sequence[Path], config: DenoisingConfig = DenoisingConfig()) -> None:
    """Save preprocessed and denoised HbO on the checkpoint's time grid.

    The first ``window_size - 1`` samples are passed through unchanged.
    """
    start = perf_counter()
    recordings = _find_recordings(paths)
    device = select_device(config.device)
    checkpoint = load_checkpoint(config.model_file, device)
    sampling_rate_hz = checkpoint.get("sampling_rate_hz")
    if (
        sampling_rate_hz is None
        or not np.isfinite(sampling_rate_hz)
        or sampling_rate_hz <= 0
    ):
        raise ValueError(
            f"Checkpoint at {config.model_file} is missing a valid sampling rate. "
            "Please retrain with `uv run main.py train`."
        )
    low_pass_hz = config.preprocessing.bandpass_hz[1]
    if low_pass_hz and sampling_rate_hz / 2 < low_pass_hz:
        raise ValueError(
            f"The checkpoint's {sampling_rate_hz:g} Hz rate aliases the "
            f"{low_pass_hz:g} Hz HbO band; retrain at a rate of at least "
            f"{2 * low_pass_hz:g} Hz."
        )
    model, normalizer, window_size = restore_denoiser(checkpoint, device)
    prefix = window_size - 1

    saved: dict[str, Path] = {}
    for path in recordings:
        recording_start = perf_counter()
        try:
            converted = convert_recording_to_hbo(path, config.preprocessing)
        except RecordingTooShortError as error:
            print(f"Skipped {path}: {error}")
            continue
        if converted is None:
            print(f"Skipped {path}: no channels survived preprocessing.")
            continue

        source_time, hbo, channel_labels = converted
        time = uniform_time_grid(source_time[-1], sampling_rate_hz)
        if time.size < window_size:
            print(
                f"Skipped {path}: {time.size} resampled samples, fewer than "
                f"the input window of {window_size}."
            )
            continue
        if path.stem in saved:
            raise ValueError(
                f"{path} and {saved[path.stem]} have the same recording stem "
                f"and would write to the same output in {config.output_dir}."
            )

        preprocessed_hbo = interpolate_hbo(source_time, hbo, time)
        denoised_scaled = denoise_signals(
            model,
            normalizer.transform(preprocessed_hbo.T),
            window_size,
            config.inference_batch_size,
            device,
        )
        denoised_hbo = normalizer.inverse_transform(denoised_scaled).T
        denoised_hbo[:prefix] = preprocessed_hbo[:prefix]

        config.output_dir.mkdir(parents=True, exist_ok=True)
        output = config.output_dir / f"{path.stem}_denoised.npz"
        np.savez(
            output,
            time=time,
            channel_labels=channel_labels,
            preprocessed_hbo=preprocessed_hbo,
            denoised_hbo=denoised_hbo,
            sampling_rate_hz=sampling_rate_hz,
        )
        figure = plot_recording_denoising(
            time, preprocessed_hbo, denoised_hbo, channel_labels
        )
        figure.savefig(output.with_suffix(".png"), dpi=150)
        if not config.show_plots:
            plt.close(figure)
        saved[path.stem] = path
        print(
            f"Denoised {path}: {channel_labels.size} channels, {time.size} samples "
            f"in {perf_counter() - recording_start:.2f} s. Saved {output}."
        )

    print(f"Denoising took {perf_counter() - start:.2f} s on {device}.")
    if config.show_plots and saved:
        plt.show()
