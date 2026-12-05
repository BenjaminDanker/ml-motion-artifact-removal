"""Run a method version on whole SNIRF recordings."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from datasets.imu import resample_motion
from evaluation.baseline import align_baseline, premotion_window
from methods.base import Denoiser, Version
from preprocessing.hbo_conversion import (
    RecordingTooShortError,
    convert_recording_to_hemoglobin,
)
from preprocessing.resampling import interpolate_hbo, uniform_time_grid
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


def main(
    version: Version, paths: Sequence[Path], output_dir: Path | None = None
) -> None:
    """Save preprocessed and denoised chromophores on a uniform time grid."""
    start = perf_counter()
    config = version.denoising
    if output_dir is None:
        output_dir = version.results_dir / "denoised"
    recordings = _find_recordings(paths)
    method = version.load(config)
    low_pass_hz = config.preprocessing.bandpass_hz[1]
    target_rate = method.sampling_rate_hz
    if target_rate is None:
        target_rate = config.preprocessing.target_sampling_rate_hz
    if target_rate is not None:
        problem = _sampling_rate_problem(target_rate, low_pass_hz, method)
        if problem is not None:
            raise ValueError(f"{version.name}: {problem}")

    saved: dict[str, Path] = {}
    for path in recordings:
        recording_start = perf_counter()
        try:
            converted = convert_recording_to_hemoglobin(
                path, config.preprocessing, include_motion=True,
            )
        except RecordingTooShortError as error:
            print(f"Skipped {path}: {error}")
            continue
        if converted is None:
            print(f"Skipped {path}: no channels survived preprocessing.")
            continue

        source_time, channel_labels = converted.time, converted.channel_labels
        sampling_rate_hz = target_rate
        if sampling_rate_hz is None:
            sampling_rate_hz = (source_time.size - 1) / source_time[-1]
            problem = _sampling_rate_problem(sampling_rate_hz, low_pass_hz, method)
            if problem is not None:
                print(f"Skipped {path}: {problem}")
                continue
        time = uniform_time_grid(source_time[-1], sampling_rate_hz)
        minimum_samples = method.minimum_samples(sampling_rate_hz)
        if time.size < minimum_samples:
            print(
                f"Skipped {path}: {time.size} resampled samples, fewer than "
                f"the {minimum_samples} required by {version.name}."
            )
            continue
        if path.stem in saved:
            raise ValueError(
                f"{path} and {saved[path.stem]} have the same recording stem "
                f"and would write to the same output in {output_dir}."
            )

        preprocessed_hbo = interpolate_hbo(source_time, converted.hbo, time)
        preprocessed_hbr = interpolate_hbo(source_time, converted.hbr, time)
        metadata = {}
        if method.requires_wavelengths:
            metadata["wavelengths"] = converted.wavelengths
        corrected, corrected_hbr = method.denoise_run(
            preprocessed_hbo.T.copy(), preprocessed_hbr.T, channel_labels,
            sampling_rate_hz, **metadata,
        )
        denoised_hbo = corrected.T

        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{path.stem}_denoised.npz"
        hbr_output = {} if corrected_hbr is None else {
            "preprocessed_hbr": preprocessed_hbr,
            "denoised_hbr": corrected_hbr.T,
        }
        arrays = dict(
            time=time,
            channel_labels=channel_labels,
            preprocessed_hbo=preprocessed_hbo,
            denoised_hbo=denoised_hbo,
            sampling_rate_hz=sampling_rate_hz,
            **hbr_output,
        )
        np.savez(output, **arrays)
        figure = plot_recording_denoising(
            time, preprocessed_hbo, denoised_hbo, channel_labels, version.family.upper()
        )
        figure.savefig(output.with_suffix(".png"), dpi=150)
        if not config.show_plots:
            plt.close(figure)
        if converted.movement is None:
            print("Baseline alignment skipped: no usable gyroscope.")
        else:
            movement = resample_motion(time, source_time, converted.movement)
            window = premotion_window(time, movement, start=int(np.searchsorted(time, 2)))
            if window is None:
                print("Baseline alignment skipped: no usable pre-motion window.")
            else:
                _save_baseline_companion(
                    output, arrays, window, version.family.upper(), config.show_plots,
                )
        saved[path.stem] = path
        print(
            f"Denoised {path}: {channel_labels.size} channels, {time.size} samples "
            f"in {perf_counter() - recording_start:.2f} s. Saved {output}."
        )

    print(f"Denoising took {perf_counter() - start:.2f} s on {method.device}.")
    if config.show_plots and saved:
        plt.show()


def _save_baseline_companion(
    output: Path, arrays: dict, window: slice, label: str, show_plots: bool,
) -> None:
    companion = dict(arrays)
    for chromophore in ("hbo", "hbr"):
        key = f"denoised_{chromophore}"
        if key not in arrays:
            continue
        aligned, offsets, valid = align_baseline(
            arrays[f"preprocessed_{chromophore}"].T, arrays[key].T, window,
        )
        companion[key] = aligned.T
        companion[f"baseline_offset_{chromophore}_m_mm"] = offsets
        companion[f"baseline_applied_{chromophore}"] = valid
    if not any(companion[key].any() for key in companion if key.startswith("baseline_applied_")):
        print("Baseline alignment skipped: no stable channel in the reference window.")
        return
    companion["baseline_window_samples"] = [window.start, window.stop]
    companion["baseline_reference"] = "early gyroscope-quiet preprocessed input"
    path = output.with_stem(f"{output.stem}_baseline_aligned")
    np.savez(path, **companion)
    channel = int(np.argmax(np.mean(
        (arrays["denoised_hbo"] - arrays["preprocessed_hbo"]) ** 2, axis=0,
    )))
    status = "baseline aligned" if companion["baseline_applied_hbo"][channel] else "baseline skipped"
    figure = plot_recording_denoising(
        arrays["time"], arrays["preprocessed_hbo"], companion["denoised_hbo"],
        arrays["channel_labels"], f"{label}, {status}", channel=channel,
    )
    figure.savefig(path.with_suffix(".png"), dpi=150)
    if not show_plots:
        plt.close(figure)
    print(f"Saved {path}.")


def _sampling_rate_problem(
    rate: float, low_pass_hz: float, method: Denoiser
) -> str | None:
    """Describe why a denoising rate cannot be used, or return None."""
    if not np.isfinite(rate) or rate <= 0:
        return "the denoising sampling rate must be finite and positive."
    if low_pass_hz and rate / 2 < low_pass_hz:
        return (
            f"the {rate:g} Hz denoising rate aliases the {low_pass_hz:g} Hz HbO band. "
            f"Use a rate of at least {2 * low_pass_hz:g} Hz."
        )
    if not method.supports_sampling_rate(rate):
        return f"the method cannot correct signals sampled at {rate:g} Hz."
    return None
