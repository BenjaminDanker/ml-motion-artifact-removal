"""Input modes shared by sequence training and inference."""

from typing import Literal

import numpy as np

from training.normalization import center_and_scale

SequenceInputMode = Literal["noisy", "tddr-first", "tddr-input", "hbo-hbr"]


def input_signals(
    noisy: np.ndarray, sampling_rate_hz: float, mode: SequenceInputMode
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the signal to correct and an optional second input channel."""
    if mode == "noisy":
        return noisy, None
    if mode == "hbo-hbr":
        raise ValueError("The HbO/HbR input mode requires both chromophores.")

    from methods.tddr.batch import tddr_batch

    corrected = tddr_batch(noisy, sampling_rate_hz)
    if mode == "tddr-first":
        return corrected, None
    return noisy, corrected


def scale_inputs(
    primary: np.ndarray, auxiliary: np.ndarray | None, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Center each channel and return the primary mean for restoring units."""
    inputs, means = center_and_scale(primary, scale)
    if auxiliary is not None:
        second, _ = center_and_scale(auxiliary, scale)
        inputs = np.stack((inputs, second), axis=1)
    return inputs, means
