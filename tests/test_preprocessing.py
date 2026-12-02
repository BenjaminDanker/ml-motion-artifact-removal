import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from config import PreprocessingConfig
from preprocessing import hbo_conversion
from preprocessing.dataset_loading import (
    RestingRun,
    align_runs,
    load_resting_state_runs,
)
from preprocessing.hbo_cache import load_hbo_cache, save_hbo_cache
from preprocessing.hemoglobin import od_to_hemoglobin_matrix


@pytest.mark.parametrize("bad_wavelength", ["amplitude", "snr", "zero", "nan", "infinity"])
def test_crop_prune_and_keep_hbo(
    tmp_path: Path,
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    bad_wavelength: str,
) -> None:
    path = write_run(tmp_path / "rest.snirf", bad_wavelength=bad_wavelength, length_unit="m")
    int2od = hbo_conversion.nirs.int2od
    od2conc = hbo_conversion.nirs.od2conc
    concentrations: list[xr.DataArray] = []

    def check_active_channels(amplitudes: xr.DataArray) -> xr.DataArray:
        np.testing.assert_array_equal(amplitudes.channel, ["S1D1"])
        np.testing.assert_array_equal(amplitudes.wavelength, [760, 850])
        return int2od(amplitudes)

    def capture_concentration(
        optical_density: xr.DataArray, geometry: xr.DataArray, dpf: xr.DataArray
    ) -> xr.DataArray:
        np.testing.assert_array_equal(dpf, [1, 1])
        result = od2conc(optical_density, geometry, dpf)
        concentrations.append(result)
        return result

    monkeypatch.setattr(hbo_conversion.nirs, "int2od", check_active_channels)
    monkeypatch.setattr(hbo_conversion.nirs, "od2conc", capture_concentration)
    converted = hbo_conversion.convert_run_to_hemoglobin(path)
    assert converted is not None
    time, hbo = converted.time, converted.hbo
    np.testing.assert_array_equal(time, np.arange(1, 28 * 8) / 8)
    assert hbo.shape == (time.size, 1)
    assert np.isfinite(hbo).all()
    expected = concentrations[0].sel(chromo="HbO").transpose("time", "channel")
    np.testing.assert_allclose(hbo, expected.pint.dequantify().to_numpy() * 1e-6)
    expected_hbr = concentrations[0].sel(chromo="HbR").transpose("time", "channel")
    np.testing.assert_allclose(
        converted.hbr, expected_hbr.pint.dequantify().to_numpy() * 1e-6,
        rtol=1e-12, atol=0,
    )
    np.testing.assert_array_equal(converted.channel_labels, ["S1D1"])
    np.testing.assert_array_equal(converted.wavelengths, [760, 850])


def test_od_matrix_matches_cedalion_conversion(
    tmp_path: Path, write_run: Callable[..., Path],
) -> None:
    recording = hbo_conversion.io.read_snirf(
        write_run(tmp_path / "recording.snirf", has_stim=False)
    )[0]
    result = hbo_conversion.preprocess_amplitudes(
        recording["amp"], recording.geo3d, PreprocessingConfig(), include_hbr=True
    )
    assert result is not None
    od, concentrations = result
    expected = np.einsum(
        "cw,wts->cts", od_to_hemoglobin_matrix((760, 850)),
        od.transpose("wavelength", "time", "channel").pint.dequantify().to_numpy(),
    )
    np.testing.assert_allclose(
        concentrations.pint.dequantify().to_numpy(), expected, rtol=1e-12, atol=1e-20
    )


@pytest.mark.parametrize("preserve_lengths", [False, True])
def test_hemoglobin_cache_preserves_run_membership_and_reads_legacy(
    tmp_path: Path, write_run: Callable[..., Path], preserve_lengths: bool,
) -> None:
    for run, duration in ((1, 34), (2, 30)):
        write_run(
            tmp_path / f"sub-1/nirs/run-{run}_task-Rest_nirs.snirf",
            duration=duration, has_stim=False,
        )
    path = tmp_path / "cache.npz"
    legacy = load_resting_state_runs(tmp_path, preserve_lengths=preserve_lengths)
    save_hbo_cache(path, legacy)
    assert all(run.hbr is None for run in load_hbo_cache(path))
    runs = load_resting_state_runs(
        tmp_path, include_hbr=True, preserve_lengths=preserve_lengths
    )
    save_hbo_cache(path, runs)
    for old, run, restored in zip(legacy, runs, load_hbo_cache(path), strict=True):
        assert (restored.dataset, restored.subject_number, restored.run_number) == (
            "ds007420", 1, run.run_number,
        )
        np.testing.assert_array_equal(restored.hbo, old.hbo)
        for name in ("time", "hbo", "hbr", "channel_labels", "wavelengths"):
            np.testing.assert_array_equal(getattr(restored, name), getattr(run, name))


def test_load_runs_in_numeric_subject_order_and_aligns_them(
    tmp_path: Path, write_run: Callable[..., Path]
) -> None:
    write_run(tmp_path / "sub-10/nirs/run-01_task-Rest_nirs.snirf", sampling_rate=12)
    write_run(tmp_path / "sub-2/nirs/run-01_task-Resting_nirs.snirf", has_stim=False)
    write_run(tmp_path / "sub-2/nirs/run-02_task-Rest_nirs.snirf")

    runs = load_resting_state_runs(tmp_path)
    assert [(run.subject_number, run.run_number) for run in runs] == [(2, 1), (2, 2), (10, 1)]
    assert all(run.hbo.shape == (223, 2) for run in runs)
    for run in runs:
        np.testing.assert_array_equal(run.time, np.arange(223) / 8)


def test_unmarked_run_uses_entire_recording(
    tmp_path: Path, write_run: Callable[..., Path]
) -> None:
    path = write_run(tmp_path / "rest.snirf", has_stim=False)
    time, hbo = hbo_conversion.convert_run_to_hbo(path)
    np.testing.assert_array_equal(time, np.arange(8 * 34) / 8)
    assert hbo.shape == (time.size, 2)


def test_whole_recording_preprocessing_ignores_rest_markers(
    tmp_path: Path, write_run: Callable[..., Path]
) -> None:
    marked = write_run(
        tmp_path / "marked.snirf", bad_outside_rest=False, bad_wavelength="zero"
    )
    unmarked = write_run(
        tmp_path / "unmarked.snirf", has_stim=False, bad_wavelength="zero"
    )

    time, hbo, labels = hbo_conversion.convert_recording_to_hbo(marked)
    expected_time, expected_hbo = hbo_conversion.convert_run_to_hbo(unmarked)
    np.testing.assert_array_equal(time, np.arange(34 * 8) / 8)
    np.testing.assert_array_equal(time, expected_time)
    np.testing.assert_array_equal(hbo, expected_hbo)
    np.testing.assert_array_equal(labels, ["S1D1"])

    rest_time, rest_hbo = hbo_conversion.convert_run_to_hbo(marked)
    np.testing.assert_array_equal(rest_time, np.arange(1, 28 * 8) / 8)
    assert rest_hbo.shape == (rest_time.size, 1)


def test_align_runs_interpolates_and_rejects_too_short_a_grid() -> None:
    first = np.arange(17) / 8
    second = np.arange(13) / 12
    runs = [
        RestingRun(1, 1, first + 3, first[:, None]),
        RestingRun(2, 1, second, (2 * second)[:, None]),
    ]
    expected = np.arange(5) / 4
    aligned = align_runs(runs, target_sampling_rate_hz=4)
    for run, slope in zip(aligned, [1, 2], strict=True):
        np.testing.assert_array_equal(run.time, expected)
        np.testing.assert_allclose(run.hbo[:, 0], slope * expected)
    with pytest.raises(ValueError, match="at least two samples"):
        align_runs(runs, target_sampling_rate_hz=0.5)


@pytest.mark.parametrize("factors", [(1, 2), (6, 6)])
def test_preprocessing_requires_unit_pathlength_factors(factors: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="unit pathlength factors"):
        PreprocessingConfig(partial_pathlength_factors=factors)


def test_no_usable_runs_names_directory_and_pattern(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"No usable resting-state runs") as error:
        load_resting_state_runs(tmp_path)
    assert str(tmp_path) in str(error.value)
    assert "*task-Rest*_nirs.snirf" in str(error.value)


def test_cedalion_import_keeps_pysnirf2_log_out_of_cwd(tmp_path: Path) -> None:
    spec = find_spec("snirf")
    assert spec is not None and spec.origin is not None
    shutil.copytree(
        Path(spec.origin).parent,
        tmp_path / "snirf",
        ignore=shutil.ignore_patterns("pysnirf2.log", "__pycache__"),
    )
    result = subprocess.run(
        [sys.executable, "-c", "import preprocessing; import cedalion"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "snirf/pysnirf2.log").is_file()
    assert not (tmp_path / "pysnirf2.log").exists()
