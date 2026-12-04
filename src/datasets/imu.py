"""Detect head movement from SNIRF gyroscope triplets."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording
    from xarray import DataArray

_GYROSCOPE = re.compile(r"(?:gyroscope|gyro)_(?:(\d+)_([xyz])|([xyz])(?:_(\d+))?)")


@dataclass(frozen=True)
class IMUMotionConfig:
    threshold_deg_per_sec: float = 5
    # Noisy sensors move the threshold up to this multiple of their median speed.
    noise_multiple: float = 4
    dilation_sec: float = 1

    def __post_init__(self) -> None:
        for value in (self.threshold_deg_per_sec, self.noise_multiple, self.dilation_sec):
            if not isfinite(value) or value < 0:
                raise ValueError(
                    "IMU threshold, noise multiple and dilation must be finite and nonnegative."
                )


def gyroscopes(
    aux: Mapping[str, "DataArray"], time: np.ndarray, *,
    skip_invalid: bool = False,
) -> list[np.ndarray]:
    """Interpolate complete XYZ sensors to the native fNIRS timestamps."""
    groups: dict[int, dict[str, DataArray]] = {}
    for name, values in aux.items():
        match = _GYROSCOPE.fullmatch(name.strip().lower())
        if match:
            leading, last_axis, first_axis, trailing = match.groups()
            sensor = int(leading or trailing or 1)
            groups.setdefault(sensor, {})[last_axis or first_axis] = values

    sensors = []
    for axes in groups.values():
        if axes.keys() != set("xyz"):
            continue
        interpolated = []
        for axis in "xyz":
            trace = axes[axis]
            native_time = trace.time.to_numpy()
            speed = trace.pint.dequantify().to_numpy().reshape(-1)
            if (
                speed.size != native_time.size
                or not np.isfinite(native_time).all() or not np.isfinite(speed).all()
            ):
                if skip_invalid:
                    break
                raise ValueError(f"Invalid gyroscope trace {trace.name!r}.")
            if np.any(np.diff(native_time) <= 0):
                native_time, indices = np.unique(native_time, return_index=True)
                speed = speed[indices]
            # Some legacy exports have a constant clock on all three axes.
            if native_time.size < 2:
                break
            interpolated.append(np.interp(time, native_time, speed))
        else:
            sensors.append(np.column_stack(interpolated))
    return sensors


def within_seconds(
    time: np.ndarray, marked_time: np.ndarray, margin_sec: float,
) -> np.ndarray:
    """Find samples at most a given distance from sorted marked samples."""
    if not marked_time.size:
        return np.zeros(time.size, dtype=bool)
    index = np.searchsorted(marked_time, time)
    before = marked_time[np.maximum(index - 1, 0)]
    after = marked_time[np.minimum(index, marked_time.size - 1)]
    near_before = (before >= time - margin_sec) & (before <= time + margin_sec)
    near_after = (after >= time - margin_sec) & (after <= time + margin_sec)
    return near_before | near_after


def motion_mask(
    sensors: list[np.ndarray], time_sec: np.ndarray,
    config: IMUMotionConfig = IMUMotionConfig(),
) -> np.ndarray:
    """Mark motion from any median-centered gyroscope and dilate in time."""
    moving = np.zeros(time_sec.size, dtype=bool)
    for sensor in sensors:
        speed = np.linalg.norm(sensor - np.median(sensor, axis=0), axis=1)
        threshold = max(
            config.threshold_deg_per_sec, config.noise_multiple * np.median(speed)
        )
        moving |= speed > threshold
    return within_seconds(time_sec, time_sec[moving], config.dilation_sec)


def recording_motion(
    recording: "Recording", config: IMUMotionConfig = IMUMotionConfig(), *,
    skip_invalid: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return native fNIRS times in seconds and the dilated IMU mask."""
    from cedalion import units

    native_time = recording["amp"].time.to_numpy()
    time = (native_time * units.Unit(recording.meta_data["TimeUnit"])).m_as("s")
    sensors = gyroscopes(recording.aux_ts, native_time, skip_invalid=skip_invalid)
    return time, motion_mask(sensors, time, config) if sensors else None


def resample_motion(
    target: np.ndarray, time: np.ndarray, movement: np.ndarray,
) -> np.ndarray:
    """Map the binary mask to the nearest sample on the native fNIRS grid."""
    right = np.clip(np.searchsorted(time, target), 1, time.size - 1)
    left = right - 1
    closest = np.where(target - time[left] <= time[right] - target, left, right)
    return movement[closest]
