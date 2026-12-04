"""Shared fixtures for pipeline tests."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pytest
import torch

from config import PathsConfig
from methods.base import Version
from methods.lstm.model import LSTMDenoiser
from methods.registry import REGISTRY

matplotlib.use("Agg")


@pytest.fixture
def version_at(tmp_path: Path) -> Callable[[str], Version]:
    paths = PathsConfig(
        raw_data_dir=tmp_path / "raw",
        processed_root=tmp_path / "processed",
        results_root=tmp_path / "results",
    )

    def make(name: str) -> Version:
        version = REGISTRY.lookup(name)
        return replace(
            version, preparation=replace(version.preparation, paths=paths)
        )

    return make


@pytest.fixture
def save_checkpoint() -> Callable[..., None]:
    def save(
        version: Version,
        rate: float = 8,
        window: int = 100,
        *,
        train_subjects: list[int] | None = None,
    ) -> None:
        version.results_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state": LSTMDenoiser(4).state_dict(),
            "normalizer": {"mean": 0.0, "std": 1.0},
            "hidden_size": 4,
            "window_size": window,
            "sampling_rate_hz": rate,
        }
        if train_subjects is not None:
            checkpoint["train_subjects"] = train_subjects
        torch.save(checkpoint, version.checkpoint_file)

    return save


@pytest.fixture
def write_run() -> Callable[..., Path]:
    def write(
        path: Path,
        *,
        has_stim: bool = True,
        bad_outside_rest: bool = True,
        bad_wavelength: str | None = None,
        length_unit: str = "mm",
        rest_duration: int = 28,
        sampling_rate: int = 8,
        duration: int = 34,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        time = np.arange(sampling_rate * duration) / sampling_rate
        in_rest = (time > 2) & (time < 2 + rest_duration)
        measurements = np.column_stack([
            1500 + (index + 5) * np.sin(2 * np.pi * 0.2 * time + index)
            for index in range(8)
        ])
        # Bad values outside rest ensure pruning uses the cropped data.
        if has_stim and bad_outside_rest:
            measurements[~in_rest] = 1e9
        if bad_wavelength == "amplitude":
            measurements[in_rest, 5] = 2e7
        if bad_wavelength == "snr":
            measurements[in_rest, 5] = np.resize([100, 4000], in_rest.sum())
        bad_values = {"zero": 0, "nan": np.nan, "infinity": np.inf}
        if bad_wavelength in bad_values:
            measurements[np.flatnonzero(in_rest)[1], 5] = bad_values[bad_wavelength]

        with h5py.File(path, "w") as file:
            file["formatVersion"] = "1.1"
            tags = file.create_group("nirs/metaDataTags")
            tags["SubjectID"] = "synthetic"
            tags["MeasurementDate"] = "2026-01-01"
            tags["MeasurementTime"] = "00:00:00Z"
            tags["LengthUnit"] = length_unit
            tags["TimeUnit"] = "s"
            tags["FrequencyUnit"] = "Hz"

            probe = file.create_group("nirs/probe")
            probe["wavelengths"] = [760.0, 850.0]
            probe["sourceLabels"] = [b"S1", b"S2"]
            probe["detectorLabels"] = [b"D1", b"D2"]
            scale = 1 if length_unit == "mm" else 1e-3
            # S1D1 and S2D1 are 30 mm. S1D2 and S2D2 are 5 and 55 mm.
            for dimension in (2, 3):
                probe[f"sourcePos{dimension}D"] = (
                    np.array([[0, 0, 0], [60, 0, 0]])[:, :dimension] * scale
                )
                probe[f"detectorPos{dimension}D"] = (
                    np.array([[30, 0, 0], [5, 0, 0]])[:, :dimension] * scale
                )

            data = file.create_group("nirs/data1")
            data["time"] = time
            data["dataTimeSeries"] = measurements
            index = 0
            for source in (1, 2):
                for detector in (1, 2):
                    for wavelength in (1, 2):
                        index += 1
                        measurement = data.create_group(f"measurementList{index}")
                        measurement["sourceIndex"] = source
                        measurement["detectorIndex"] = detector
                        measurement["wavelengthIndex"] = wavelength
                        measurement["dataType"] = 1
                        measurement["dataTypeIndex"] = 1

            if has_stim:
                stim = file.create_group("nirs/stim1")
                stim["name"] = "rest"
                stim["data"] = [[2.0, rest_duration, 1.0], [0.0, 1.0, 1.0]]
        return path

    return write


@pytest.fixture
def add_gyro() -> Callable[..., None]:
    def add(path: Path, *pulses: float) -> None:
        with h5py.File(path, "r+") as file:
            duration = file["nirs/data1/time"][-1]
            time = np.arange(0, duration + 0.05, 0.05)
            for index, axis in enumerate("xyz", start=1):
                aux = file.create_group(f"nirs/aux{index}")
                aux["name"] = f"gyroscope_1_{axis}"
                aux["time"] = time
                values = np.full(time.size, 40.0)
                if axis == "x":
                    for pulse in pulses:
                        values[np.isclose(time, pulse)] += 10
                aux["dataTimeSeries"] = values

    return add
