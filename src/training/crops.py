"""Sample complete crops from length-preserving dataset backgrounds."""

import numpy as np

from training.background import RaggedBackground
from training.splits import DatasetSplits


class BalancedCropSampler:
    """Draw a dataset, a subject, a row, and a crop start in that order."""

    def __init__(
        self, background: RaggedBackground, splits: DatasetSplits,
        subset: str, crop_length: int, weights: tuple[float, ...] | None = None,
    ) -> None:
        probabilities = np.asarray(
            weights if weights is not None else np.ones(len(splits)), dtype=float
        )
        if (
            probabilities.shape != (len(splits),)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.any(probabilities > 0)
        ):
            raise ValueError(
                "Provide finite, nonnegative weights, with one positive weight."
            )
        if crop_length < 1:
            raise ValueError("Crop length must be positive.")

        self.background = background
        self.crop_length = crop_length
        self.stops = np.diff(background.offsets) - crop_length + 1
        self.by_dataset: list[list[np.ndarray]] = []
        for (name, split), weight in zip(splits.items(), probabilities, strict=True):
            dataset_rows = np.flatnonzero(background.datasets == name)
            rows = dataset_rows[getattr(split, subset)]
            rows = rows[self.stops[rows] > 0]
            subjects = background.subject_numbers[rows]
            groups = [rows[subjects == subject] for subject in np.unique(subjects)]
            if weight > 0 and not groups:
                raise ValueError(f"No rows in the {name} {subset} split fit a crop.")
            self.by_dataset.append(groups)
        probabilities /= probabilities.max()
        self.probabilities = probabilities / probabilities.sum()

    def sample(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw one batch with replacement."""
        datasets = rng.choice(
            len(self.by_dataset), size=batch_size, p=self.probabilities
        )
        chosen = np.empty(batch_size, dtype=int)
        for index, dataset in enumerate(datasets):
            groups = self.by_dataset[dataset]
            rows = groups[rng.integers(len(groups))]
            chosen[index] = rows[rng.integers(rows.size)]
        starts = self.background.offsets[chosen] + rng.integers(0, self.stops[chosen])
        return self.background.signals[starts[:, None] + np.arange(self.crop_length)]
