"""Pair each noisy window with the clean value at its last sample."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class SlidingWindowDataset(Dataset):
    """Every full window of ``window_size`` noisy samples in every signal.

    Items are ``(noisy_window, clean_target)`` where ``noisy_window`` has shape
    (window_size, 1) and ``clean_target`` is the clean value at the window's
    last sample.
    """

    def __init__(self, clean: np.ndarray, noisy: np.ndarray, window_size: int) -> None:
        if clean.ndim != 2 or noisy.ndim != 2:
            raise ValueError("Expected clean and noisy arrays of signal rows.")
        if clean.shape != noisy.shape:
            raise ValueError(f"Clean shape {clean.shape} differs from noisy {noisy.shape}.")
        if window_size < 1:
            raise ValueError("The window size must be positive.")
        if clean.shape[1] < window_size:
            raise ValueError(
                f"Signals have {clean.shape[1]} samples, fewer than the "
                f"window size of {window_size}."
            )

        self.clean = torch.from_numpy(clean)
        self.noisy = torch.from_numpy(noisy)
        self.window_size = window_size
        self.windows_per_signal = clean.shape[1] - window_size + 1

    def __len__(self) -> int:
        return self.clean.shape[0] * self.windows_per_signal

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal_index, window_start = divmod(index, self.windows_per_signal)
        window_end = window_start + self.window_size

        noisy_window = self.noisy[signal_index, window_start:window_end].unsqueeze(-1)
        clean_target = self.clean[signal_index, window_end - 1]
        return noisy_window, clean_target


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
