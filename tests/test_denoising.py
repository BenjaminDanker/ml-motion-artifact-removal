import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from config import DenoisingConfig
from model.lstm_denoiser import LSTMDenoiser
from pipelines import denoise_recordings


def test_denoise_requires_a_checkpoint(tmp_path: Path) -> None:
    recording = tmp_path / "recording.snirf"
    recording.touch()
    config = DenoisingConfig(model_file=tmp_path / "missing.pt", device="cpu")

    with pytest.raises(FileNotFoundError, match="Checkpoint.*uv run main.py train"):
        denoise_recordings.main([recording], config)


def test_denoise_requires_a_saved_sampling_rate(tmp_path: Path) -> None:
    recording = tmp_path / "recording.snirf"
    recording.touch()
    config = DenoisingConfig(model_file=tmp_path / "old.pt", device="cpu")
    torch.save({"window_size": 20}, config.model_file)

    with pytest.raises(
        ValueError, match="sampling rate.*retrain with `uv run main.py train`"
    ):
        denoise_recordings.main([recording], config)


def test_denoise_requires_snirf_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No SNIRF files found") as error:
        denoise_recordings.main([tmp_path])
    assert str(tmp_path) in str(error.value)


def test_denoise_skips_a_recording_shorter_than_the_model_window(
    tmp_path: Path,
    write_run: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_run(tmp_path / "short.snirf", has_stim=False, duration=12)
    config = DenoisingConfig(
        model_file=tmp_path / "model.pt", output_dir=tmp_path / "output", device="cpu"
    )
    torch.save(
        {
            "model_state": LSTMDenoiser(4).state_dict(),
            "normalizer": {"mean": 0.0, "std": 1.0},
            "hidden_size": 4,
            "window_size": 100,
            "sampling_rate_hz": 8.0,
        },
        config.model_file,
    )

    denoise_recordings.main([path], config)

    assert not config.output_dir.exists()
    stdout = capsys.readouterr().out
    assert "96 resampled samples, fewer than the input window of 100" in stdout


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["denoise"], "denoise requires at least one SNIRF file or folder path"),
        *[
            ([stage, "input.snirf"], f"{stage} does not accept paths")
            for stage in ("prepare", "train", "evaluate", "all")
        ],
        (
            ["train", "--output-dir", "output"],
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
