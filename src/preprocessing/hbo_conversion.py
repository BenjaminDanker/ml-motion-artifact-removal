"""Convert fNIRS amplitudes to hemoglobin with Cedalion."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import xarray as xr
from cedalion import io, nirs, units
from cedalion.dataclasses import Recording
from cedalion.sigproc import frequency, motion_correct, quality

from config import PreprocessingConfig
from datasets import ds007420
from datasets.imu import recording_motion, resample_motion


class RecordingTooShortError(ValueError):
    """The SNIRF recording has too few samples for HbO preprocessing."""


@dataclass(frozen=True)
class HemoglobinRecording:
    """Sample times and both chromophores in M·mm (time, channel)."""

    time: np.ndarray
    hbo: np.ndarray
    hbr: np.ndarray
    channel_labels: np.ndarray
    wavelengths: np.ndarray
    movement: np.ndarray | None = None


def _prune_channels(
    amplitudes: xr.DataArray, geometry: xr.DataArray, config: PreprocessingConfig
) -> xr.DataArray:
    # Cedalion uses population standard deviation. Adjust the threshold to match
    # the sample standard deviation in Homer3.
    n_samples = amplitudes.sizes["time"]
    snr_threshold = config.snr_threshold / np.sqrt((n_samples - 1) / n_samples)
    values = amplitudes.pint.dequantify()
    valid_samples = np.isfinite(values) & (values != 0)
    valid_intensity = valid_samples.all("time")
    intensity_unit = amplitudes.pint.units
    safe_amplitudes = amplitudes.where(valid_samples, 0 * intensity_unit)
    _, snr_mask = quality.snr(safe_amplitudes, snr_thresh=snr_threshold)
    min_amp, max_amp = (value * intensity_unit for value in config.intensity_range)
    _, amp_mask = quality.mean_amp(safe_amplitudes, (min_amp, max_amp))

    # Cedalion rounds distances in the geometry's unit and uses strict bounds.
    # Work in mm and include the endpoints as Homer3 does.
    min_dist, max_dist = (value * units.mm for value in config.source_detector_range_mm)
    distances, dist_mask = quality.sd_dist(amplitudes, geometry, (min_dist, max_dist))
    dist_mask = dist_mask | (distances == min_dist) | (distances == max_dist)

    # prune_ch collapses the masks across wavelengths, keeping only pairs that
    # pass every criterion at both wavelengths.
    masks = [valid_intensity, snr_mask, amp_mask, dist_mask]
    pruned, _ = quality.prune_ch(amplitudes, masks, "all")
    return pruned


def _load_amplitudes(
    path: Path, reader: Callable[[Path], Recording] | None = None
) -> tuple[Recording, xr.DataArray]:
    recording = io.read_snirf(path)[0] if reader is None else reader(path)
    amplitudes = recording["amp"]
    if amplitudes.sizes["wavelength"] != 2:
        raise ValueError(f"Expected two wavelengths in {path}.")
    return recording, amplitudes


def _preprocess_recording(
    recording: Recording,
    amplitudes: xr.DataArray,
    time: np.ndarray,
    config: PreprocessingConfig,
) -> HemoglobinRecording | None:
    amplitudes = amplitudes.assign_coords(time=("time", time, {"units": "s"}))
    geometry = recording.geo3d.pint.to("mm")
    processed = preprocess_amplitudes(amplitudes, geometry, config, include_hbr=True)
    if processed is None:
        return None
    _, hemoglobin = processed
    values = hemoglobin.pint.dequantify()
    return HemoglobinRecording(
        time, values.sel(chromo="HbO").to_numpy(), values.sel(chromo="HbR").to_numpy(),
        values.channel.to_numpy().astype(str), amplitudes.wavelength.to_numpy(),
    )


def convert_run_to_hbo(
    run_path: Path, config: PreprocessingConfig = PreprocessingConfig(),
    *, rest_block_sec: tuple[float, float] | None = None,
    reader: Callable[[Path], Recording] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return time from rest onset in seconds and active HbO in M·mm."""
    converted = convert_run_to_hemoglobin(
        run_path, config, rest_block_sec=rest_block_sec, reader=reader
    )
    return (converted.time, converted.hbo) if converted is not None else None


def convert_run_to_hemoglobin(
    run_path: Path, config: PreprocessingConfig = PreprocessingConfig(),
    *, rest_block_sec: tuple[float, float] | None = None,
    reader: Callable[[Path], Recording] | None = None,
    rest_block_reader: Callable[[Recording], tuple[float, float] | None] = (
        ds007420.rest_block
    ),
) -> HemoglobinRecording | None:
    """Return both chromophores from the selected rest block."""
    recording, amplitudes = _load_amplitudes(run_path, reader)
    time = amplitudes.time.to_numpy()
    time_unit = units.Unit(recording.meta_data["TimeUnit"])
    if rest_block_sec is None:
        block = rest_block_reader(recording)
    else:
        time = ((time - time[0]) * time_unit).m_as("s") if time.size else time
        time_unit = units.s
        block = rest_block_sec
    onset = time[0] if time.size else 0
    if block is not None:
        onset, stop = block
        in_rest = (time > onset) & (time < stop)
        time = time[in_rest]
        amplitudes = amplitudes.isel(time=in_rest)
    time = ((time - onset) * time_unit).m_as("s")
    if time.size < 2:
        warnings.warn(
            f"Fewer than two rest samples in {run_path}; skipping run.", stacklevel=2
        )
        return None

    converted = _preprocess_recording(recording, amplitudes, time, config)
    if converted is None:
        warnings.warn(f"No active channels in {run_path}; skipping run.", stacklevel=2)
    return converted


def convert_recording_to_hbo(
    path: Path, config: PreprocessingConfig = PreprocessingConfig(),
    *, reader: Callable[[Path], Recording] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return whole-recording time in seconds, HbO in M·mm, and kept labels.

    HbO has shape (time, channel). Return None if no channel survives.
    """
    converted = convert_recording_to_hemoglobin(path, config, reader=reader)
    if converted is None:
        return None
    return converted.time, converted.hbo, converted.channel_labels


def convert_recording_to_hemoglobin(
    path: Path, config: PreprocessingConfig = PreprocessingConfig(),
    *, reader: Callable[[Path], Recording] | None = None, include_motion: bool = False,
) -> HemoglobinRecording | None:
    """Return both chromophores from the full recording."""
    recording, amplitudes = _load_amplitudes(path, reader)
    time = amplitudes.time.to_numpy()
    if time.size < 2:
        raise RecordingTooShortError("Fewer than two samples for HbO preprocessing.")
    time = ((time - time[0]) * units.Unit(recording.meta_data["TimeUnit"])).m_as("s")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError(
            f"Expected finite, strictly increasing sample times in {path}."
        )

    try:
        converted = _preprocess_recording(recording, amplitudes, time, config)
    except ValueError as error:
        # SciPy reports insufficient samples in the preprocessing filters.
        message = str(error)
        if "greater than padlen" in message or "window_length must be less" in message:
            raise RecordingTooShortError(
                "Too few samples for HbO preprocessing."
            ) from error
        raise

    if include_motion and converted is not None:
        native, mask = recording_motion(recording, skip_invalid=True)
        if mask is not None:
            motion = resample_motion(converted.time + native[0], native, mask)
            converted = replace(converted, movement=motion)
    return converted


def preprocess_amplitudes(
    amplitudes: xr.DataArray, geometry: xr.DataArray, config: PreprocessingConfig,
    *, include_hbr: bool = False,
) -> tuple[xr.DataArray, xr.DataArray] | None:
    """Prune, convert to OD, motion-correct, filter and convert to hemoglobin.

    Return filtered OD and HbO in M·mm (time, channel). With HbR enabled,
    return both chromophores (chromo, time, channel).
    """
    amplitudes = _prune_channels(amplitudes, geometry, config)
    if amplitudes.sizes["channel"] == 0:
        return None

    # Homer3 takes the magnitude before OD. Cedalion expects positive inputs.
    corrected = nirs.int2od(abs(amplitudes))
    # Cedalion uses p to scale SciPy's smoothing residual bound, whereas Homer3
    # uses p as the csaps smoothing weight. Cedalion also applies an internal
    # order-4 low-pass before padding. Homer3 filters after padding with order 3.
    if config.apply_splinesg:
        corrected = motion_correct.motion_correct_splineSG(
            corrected,
            p=config.spline_p,
            frame_size=config.spline_frame_size_sec * units.s,
        )

    # Homer3 applies separate order-3 low-pass and order-5 high-pass filters.
    # Use Cedalion's single-cutoff branches to preserve those orders.
    high_pass, low_pass = (value * units.Hz for value in config.bandpass_hz)
    if low_pass.magnitude:
        corrected = frequency.freq_filter(
            corrected, 0 * units.Hz, low_pass, butter_order=3
        )
    if high_pass.magnitude:
        corrected = frequency.freq_filter(
            corrected, high_pass, 0 * units.Hz, butter_order=5
        )

    dpf = xr.DataArray(
        np.asarray(config.partial_pathlength_factors),
        dims="wavelength",
        coords={"wavelength": corrected.wavelength},
    )
    # Cedalion provides the Prahl extinction spectrum. Homer3 defaults to Wray.
    concentration = nirs.od2conc(corrected, geometry, dpf)
    if include_hbr:
        concentration = concentration.transpose("chromo", "time", "channel")
    else:
        concentration = concentration.sel(chromo="HbO").transpose("time", "channel")
    # With unit DPF, Cedalion divides by a reference 1 mm. Restore that length
    # to get the M·mm values used for the simulation amplitudes.
    hemoglobin = (concentration * units.mm).pint.to("M * mm")
    return corrected, hemoglobin
