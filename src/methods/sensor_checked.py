"""Derive versions that train on sensor-checked background crops."""

from collections.abc import Collection, Iterable
from dataclasses import replace
from statistics import mean

from methods.base import Version
from methods.sequence import SequenceVersion

TWIN_SUFFIX = "-sc"


def sensor_checked_twins(
    versions: Iterable[Version],
    datasets: tuple[str, ...],
    *,
    exclude: Collection[str] = (),
) -> tuple[SequenceVersion, ...]:
    """Copy crop recipes and redirect post-processing to their twins."""
    candidates = [
        version for version in versions
        if isinstance(version, SequenceVersion) and version.name not in exclude
    ]
    checkpoints = {version.name for version in candidates if version.trainable}
    twins = []
    for version in candidates:
        source = version.checkpoint_source
        if not version.trainable and source not in checkpoints:
            continue
        training = version.training
        if training is not None:
            training = replace(training, step_seeded_batches=True)
        weights = version.background_weights
        if weights is not None:
            by_dataset = dict(
                zip(version.background_datasets, weights, strict=True)
            )
            new_weight = mean(weights)
            weights = tuple(
                by_dataset.get(dataset, new_weight) for dataset in datasets
            )
        twins.append(replace(
            version,
            name=f"{version.name}{TWIN_SUFFIX}",
            training=training,
            checkpoint_source=f"{source}{TWIN_SUFFIX}" if source else None,
            background_datasets=datasets,
            background_weights=weights,
            legacy_background=False,
            imu_clean_background=True,
            imu_require_sensor=True,
        ))
    return tuple(twins)
