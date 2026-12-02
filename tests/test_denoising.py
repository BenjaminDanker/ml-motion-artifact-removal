import runpy
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from methods.base import Version
from methods.none.versions import IdentityDenoiser
from pipelines import denoise_recordings
from preprocessing import hbo_conversion


def test_denoise_requires_a_checkpoint(
    tmp_path: Path, version_at: Callable[[str], Version]
) -> None:
    recording = tmp_path / "recording.snirf"
    recording.touch()
    version = version_at("lstm_v1")

    with pytest.raises(FileNotFoundError, match=f"Checkpoint.*train {version.name}"):
        denoise_recordings.main(version, [recording])


def test_denoise_requires_a_saved_sampling_rate(
    tmp_path: Path, version_at: Callable[[str], Version]
) -> None:
    recording = tmp_path / "recording.snirf"
    recording.touch()
    version = version_at("lstm_v1")
    version.results_dir.mkdir(parents=True)
    torch.save({"window_size": 20}, version.checkpoint_file)

    with pytest.raises(ValueError, match=f"sampling rate.*retrain.*{version.name}"):
        denoise_recordings.main(version, [recording])


def test_denoise_requires_snirf_files(
    tmp_path: Path, version_at: Callable[[str], Version]
) -> None:
    with pytest.raises(FileNotFoundError, match="No SNIRF files found") as error:
        denoise_recordings.main(version_at("lstm_v1"), [tmp_path])
    assert str(tmp_path) in str(error.value)


def test_denoise_skips_a_recording_shorter_than_the_model_window(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    save_checkpoint: Callable[..., None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_run(tmp_path / "short.snirf", has_stim=False, duration=12)
    version = version_at("lstm_v1")
    version = replace(version, denoising=replace(version.denoising, device="cpu"))
    save_checkpoint(version)

    denoise_recordings.main(version, [path])

    assert not (version.results_dir / "denoised").exists()
    stdout = capsys.readouterr().out
    assert "96 resampled samples, fewer than the 100 required" in stdout


def test_denoise_rejects_an_aliasing_checkpoint_rate(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    save_checkpoint: Callable[..., None],
) -> None:
    path = tmp_path / "recording.snirf"
    path.touch()
    version = version_at("lstm_v1")
    save_checkpoint(version, rate=0.5)

    with pytest.raises(ValueError, match="aliases the 0.5 Hz HbO band"):
        denoise_recordings.main(version, [path])


def test_denoise_skips_an_unsupported_native_rate_and_continues(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    version = version_at("splinesg_v1")
    slow = write_run(tmp_path / "slow.snirf", has_stim=False, sampling_rate=4)
    supported = write_run(tmp_path / "supported.snirf", has_stim=False)

    denoise_recordings.main(version, [slow, supported])

    output_dir = version.results_dir / "denoised"
    assert {path.name for path in output_dir.iterdir()} == {
        "supported_denoised.npz", "supported_denoised.png"
    }
    with np.load(output_dir / "supported_denoised.npz") as result:
        assert result["sampling_rate_hz"] == 8
        assert np.isfinite(result["denoised_hbo"]).all()
        assert np.any(result["denoised_hbo"] != result["preprocessed_hbo"])
    stdout = capsys.readouterr().out
    assert (
        f"Skipped {slow}: the method cannot correct signals sampled at 4 Hz" in stdout
    )
    assert f"Denoised {supported}:" in stdout


def test_denoise_rejects_an_unsupported_target_rate_before_preprocessing(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = version_at("splinesg_v1")
    preprocessing = replace(version.denoising.preprocessing, target_sampling_rate_hz=4)
    version = replace(
        version, denoising=replace(version.denoising, preprocessing=preprocessing)
    )
    recording = tmp_path / "recording.snirf"
    recording.touch()

    def unexpected_conversion(*args: object, **kwargs: object) -> None:
        pytest.fail("An unsupported target rate should be rejected before conversion.")

    monkeypatch.setattr(
        denoise_recordings, "convert_recording_to_hemoglobin", unexpected_conversion
    )
    with pytest.raises(
        ValueError, match=f"{version.name}: .*cannot correct signals sampled at 4 Hz"
    ):
        denoise_recordings.main(version, [recording])
    assert not (version.results_dir / "denoised").exists()


def test_uncorrected_recording_uses_low_pass_only(
    tmp_path: Path,
    version_at: Callable[[str], Version],
    write_run: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    version = version_at("none_v1")
    path = write_run(tmp_path / "recording.snirf", has_stim=False, sampling_rate=12)
    output_dir = tmp_path / "custom-output"
    run_denoise = IdentityDenoiser.denoise_run
    calls = []

    def unexpected_spline(*args: object, **kwargs: object) -> None:
        pytest.fail("Uncorrected denoising must skip SplineSG preprocessing.")

    monkeypatch.setattr(
        hbo_conversion.motion_correct, "motion_correct_splineSG", unexpected_spline
    )

    def capture_run(
        method: IdentityDenoiser, hbo: np.ndarray, hbr: np.ndarray,
        labels: np.ndarray, rate: float,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        assert hbo.shape == hbr.shape
        assert not np.array_equal(hbo, hbr)
        calls.append(labels.tolist())
        return run_denoise(method, hbo, hbr, labels, rate)

    monkeypatch.setattr(IdentityDenoiser, "denoise_run", capture_run)
    denoise_recordings.main(version, [path], output_dir)
    assert calls == [["S1D1", "S2D1"]]

    with np.load(output_dir / "recording_denoised.npz") as result:
        assert result["sampling_rate_hz"] == 12
        np.testing.assert_array_equal(
            result["preprocessed_hbo"], result["denoised_hbo"]
        )
    assert (output_dir / "recording_denoised.png").is_file()
    assert not (version.results_dir / "denoised").exists()


@pytest.mark.parametrize("name", ["none_v1", "tddr_v1", "wavelet_v1", "splinesg_v1"])
def test_default_run_denoising_matches_row_interface(
    name: str, version_at: Callable[[str], Version],
) -> None:
    hbo = np.random.default_rng(5).normal(size=(3, 240)) * 1e-4
    version = version_at(name)
    method = version.load(version.evaluation)
    row_times, run_times = [], []
    expected = method.denoise(hbo, 8, signal_seconds=row_times)
    corrected, hbr = method.denoise_run(
        hbo, -hbo, np.array(["S1D1", "S1D2", "S2D2"]), 8,
        signal_seconds=run_times,
    )
    np.testing.assert_array_equal(corrected, expected)
    assert hbr is None and len(row_times) == len(run_times) == len(hbo)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["denoise", "lstm_v1"],
            "denoise requires at least one SNIRF file or folder path",
        ),
        (["prepare"], "prepare requires a VERSION"),
        (["list", "lstm_v1"], "list does not accept a VERSION"),
        (["train", "unknown_v1"], "Known versions: lstm_v1_last-sample"),
        *[
            ([stage, "lstm_v1", "input.snirf"], f"{stage} does not accept paths")
            for stage in ("prepare", "train", "evaluate", "all")
        ],
        (
            ["train", "lstm_v1", "--output-dir", "output"],
            "--output-dir is only supported by denoise",
        ),
    ],
)
def test_cli_rejects_invalid_stage_arguments(args: list[str], message: str) -> None:
    main_path = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run(
        [sys.executable, str(main_path), *args],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert message in result.stderr


def test_cli_accepts_intermixed_denoising_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_path = Path(__file__).resolve().parents[1] / "main.py"
    calls = []

    def denoise(version: Version, paths: list[Path], output_dir: Path) -> None:
        calls.append((version.name, paths, output_dir))

    monkeypatch.setattr(denoise_recordings, "main", denoise)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(main_path), "denoise", "tddr_v1", "first.snirf",
            "--output-dir", "output", "folder",
        ],
    )
    runpy.run_path(str(main_path), run_name="__main__")
    assert calls == [
        ("tddr_v1_cedalion", [Path("first.snirf"), Path("folder")], Path("output"))
    ]
