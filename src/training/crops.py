"""Sample complete crops from length-preserving dataset backgrounds."""

import numpy as np

from training.background import RaggedBackground
from training.splits import DatasetSplits


def sample_crops(
    background: np.ndarray,
    rows: np.ndarray,
    crop_length: int,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw random complete crops with replacement from the supplied rows."""
    chosen = rng.choice(rows, size=batch_size)
    stops = background.shape[1] - crop_length + 1
    starts = rng.integers(0, stops, size=batch_size)
    samples = starts[:, None] + np.arange(crop_length)
    return background[chosen[:, None], samples]


def _dataset_weights(
    splits: DatasetSplits, weights: tuple[float, ...] | None
) -> np.ndarray:
    values = np.asarray(
        weights if weights is not None else np.ones(len(splits)), dtype=float
    )
    if (
        values.shape != (len(splits),)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.any(values > 0)
    ):
        raise ValueError(
            "Provide finite, nonnegative weights, with one positive weight."
        )
    return values


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    scaled = weights / weights.max()
    return scaled / scaled.sum()


class BalancedCropSampler:
    """Draw a dataset, a subject, a row, and a crop start in that order."""

    def __init__(
        self, background: RaggedBackground, splits: DatasetSplits,
        subset: str, crop_length: int, weights: tuple[float, ...] | None = None,
    ) -> None:
        values = _dataset_weights(splits, weights)
        if crop_length < 1:
            raise ValueError("Crop length must be positive.")

        self.background = background
        self.crop_length = crop_length
        self.stops = np.diff(background.offsets) - crop_length + 1
        self.by_dataset: list[list[np.ndarray]] = []
        for (name, split), weight in zip(splits.items(), values, strict=True):
            dataset_rows = np.flatnonzero(background.datasets == name)
            rows = dataset_rows[getattr(split, subset)]
            rows = rows[self.stops[rows] > 0]
            subjects = background.subject_numbers[rows]
            groups = [rows[subjects == subject] for subject in np.unique(subjects)]
            if weight > 0 and not groups:
                raise ValueError(f"No rows in the {name} {subset} split fit a crop.")
            self.by_dataset.append(groups)
        self.probabilities = _normalize_weights(values)

    def sample(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw one batch with replacement."""
        _, samples = self.sample_indices(batch_size, rng)
        return self.background.signals[samples]

    def sample_indices(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return rows and their absolute sample indices in the ragged arrays."""
        datasets = rng.choice(
            len(self.by_dataset), size=batch_size, p=self.probabilities
        )
        chosen = np.empty(batch_size, dtype=int)
        for index, dataset in enumerate(datasets):
            groups = self.by_dataset[dataset]
            rows = groups[rng.integers(len(groups))]
            chosen[index] = rows[rng.integers(rows.size)]
        starts = self.background.offsets[chosen] + rng.integers(0, self.stops[chosen])
        return chosen, starts[:, None] + np.arange(self.crop_length)


class BalancedRunCropSampler:
    """Draw a dataset, subject, run, channel subset, and common crop start."""

    def __init__(
        self, background: RaggedBackground, splits: DatasetSplits,
        subset: str, crop_length: int, channels: int,
        weights: tuple[float, ...] | None = None,
    ) -> None:
        if background.run_numbers is None:
            raise ValueError("Prepare the background again to get run metadata.")
        if min(crop_length, channels) < 1:
            raise ValueError("Crop length and channel count must be positive.")

        self.offsets = background.offsets
        self.stops = np.diff(self.offsets) - crop_length + 1
        self.crop_length = crop_length
        self.channels = channels
        values = _dataset_weights(splits, weights)
        self.skipped_runs: dict[str, int] = {}
        self.by_dataset: list[list[list[np.ndarray]]] = []
        for (name, split), weight in zip(splits.items(), values, strict=True):
            dataset_rows = np.flatnonzero(background.datasets == name)
            rows = dataset_rows[getattr(split, subset)]
            subjects = background.subject_numbers[rows]
            groups = []
            skipped = 0
            for subject in np.unique(subjects):
                subject_rows = rows[subjects == subject]
                run_numbers = background.run_numbers[subject_rows]
                runs = []
                for run in np.unique(run_numbers):
                    run_rows = subject_rows[run_numbers == run]
                    if len(run_rows) < channels:
                        skipped += 1
                    elif np.all(self.stops[run_rows] > 0):
                        runs.append(run_rows)
                if runs:
                    groups.append(runs)
            self.skipped_runs[name] = skipped
            if weight > 0 and not groups:
                raise ValueError(
                    f"No runs in the {name} {subset} split fit a crop of "
                    f"{channels} channels. Skipped {skipped} runs with fewer channels."
                )
            self.by_dataset.append(groups)
        self.probabilities = _normalize_weights(values)

    def sample_indices(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return run channel rows and sample indices of each shared interval."""
        datasets = rng.choice(
            len(self.by_dataset), size=batch_size, p=self.probabilities
        )
        chosen = np.empty((batch_size, self.channels), dtype=int)
        starts = np.empty(batch_size, dtype=int)
        for index, dataset in enumerate(datasets):
            groups = self.by_dataset[dataset]
            runs = groups[rng.integers(len(groups))]
            rows = runs[rng.integers(len(runs))]
            chosen[index] = rng.choice(rows, size=self.channels, replace=False)
            starts[index] = rng.integers(self.stops[rows].min())
        return chosen, (
            (self.offsets[chosen] + starts[:, None])[..., None]
            + np.arange(self.crop_length)
        )
