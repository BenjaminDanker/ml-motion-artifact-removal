"""Denoising whole signals with a trained model."""

from time import perf_counter

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def denoise_signals(
    model: nn.Module,
    noisy: np.ndarray,
    window_size: int,
    batch_size: int,
    device: torch.device,
    *,
    signal_seconds: list[float] | None = None,
) -> np.ndarray:
    """Denoise each row of ``noisy`` (normalized float32) with a sliding window.

    Each window yields one prediction for its last sample, so every sample from
    index ``window_size - 1`` onward gets exactly one prediction. The first
    ``window_size - 1`` samples have no full window behind them and are passed
    through unchanged. If supplied, signal_seconds records each row's elapsed time.

    Returns:
        Array with the same shape as ``noisy``.
    """
    if noisy.ndim != 2 or not 1 <= window_size <= noisy.shape[1]:
        raise ValueError("Expected signal rows with at least one full window each.")
    if batch_size < 1:
        raise ValueError("The inference batch size must be positive.")
    model.eval()
    denoised = noisy.copy()

    for signal_index, signal in enumerate(noisy):
        start_time = perf_counter()
        samples = torch.from_numpy(signal).to(device)
        windows = samples.unfold(0, window_size, 1).unsqueeze(-1)
        predictions = [
            model(windows[start : start + batch_size])
            for start in range(0, len(windows), batch_size)
        ]
        denoised[signal_index, window_size - 1 :] = torch.cat(predictions).cpu().numpy()
        if signal_seconds is not None:
            signal_seconds.append(perf_counter() - start_time)

    return denoised
