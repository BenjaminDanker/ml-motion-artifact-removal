"""Scale noisy inputs and clean targets with training-set statistics."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Normalizer:
    """Apply the same affine scaling to noisy inputs and clean targets."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError(
                "Normalization requires a finite mean and a finite, positive "
                "standard deviation."
            )

    @classmethod
    def fit(cls, signals: np.ndarray) -> "Normalizer":
        if not signals.size or not np.isfinite(signals).all():
            raise ValueError("Normalization requires nonempty, finite signals.")
        return cls(mean=float(signals.mean()), std=float(signals.std()))

    def transform(self, signals: np.ndarray) -> np.ndarray:
        return ((signals - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, signals: np.ndarray) -> np.ndarray:
        return signals.astype(np.float64) * self.std + self.mean


def center_and_scale(
    signals: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Scale centered signals and return their means for restoring units."""
    means = signals.mean(axis=-1, keepdims=True)
    return ((signals - means) / scale).astype(np.float32), means
