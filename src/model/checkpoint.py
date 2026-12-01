"""Load the denoiser and its inference settings from a checkpoint."""

from pathlib import Path
from typing import NotRequired, TypedDict

import torch

from model.lstm_denoiser import LSTMDenoiser
from training.normalization import Normalizer


class Checkpoint(TypedDict):
    """Saved weights, model settings, and training-data metadata."""

    model_state: dict[str, torch.Tensor]
    normalizer: dict[str, float]
    hidden_size: int
    window_size: int
    sampling_rate_hz: NotRequired[float]


def load_checkpoint(path: Path, device: torch.device) -> Checkpoint:
    """Read a trained checkpoint, mapping its weights to the selected device."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint file is missing at {path}. "
            "Run `uv run main.py train` to create it."
        )
    return torch.load(path, map_location=device, weights_only=True)


def restore_denoiser(
    checkpoint: Checkpoint, device: torch.device
) -> tuple[LSTMDenoiser, Normalizer, int]:
    """Restore the model, input normalizer, and window size for inference."""
    model = LSTMDenoiser(checkpoint["hidden_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, Normalizer(**checkpoint["normalizer"]), checkpoint["window_size"]
