"""Train a learned method version on its prepared subject split."""

from __future__ import annotations

from typing import TYPE_CHECKING

from methods.base import Version
from methods.sequence import SequenceVersion

if TYPE_CHECKING:
    from benchmark.settings import BenchmarkConfig


def check_workers(version: Version, workers: int) -> None:
    """Reject a worker count the version cannot use."""
    if workers < 0:
        raise ValueError("--workers must be nonnegative.")
    if (
        not isinstance(version, SequenceVersion) or not version.trainable
        or version.training is None or not version.training.step_seeded_batches
    ):
        raise ValueError(
            "--workers requires a trainable version with step_seeded_batches."
        )


def main(
    version: Version, benchmark: BenchmarkConfig | None = None, *,
    workers: int | None = None,
) -> None:
    """Fit versions that train their own weights."""
    if workers is not None:
        check_workers(version, workers)
    if (source := version.checkpoint_source) is not None:
        print(f"{version.name}: reuses the {source} checkpoint.")
        return
    config = version.training
    if config is None:
        print(f"{version.name}: nothing to train.")
        return

    import matplotlib.pyplot as plt

    import numpy as np

    from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2
    from pipelines.prepared_data import check_prepared_split, load_prepared_data
    from pipelines.reporting import write_report
    from training.background import RaggedBackground
    from training.splits import SignalSplit
    from visualization.plots import plot_loss_curves

    data, split = load_prepared_data(version)
    benchmark = benchmark or (BENCHMARK_V2 if isinstance(split, dict) else BENCHMARK_V1)
    check_prepared_split(version, split, benchmark)
    if workers is None:
        result = version.train(data, split)
    else:
        assert isinstance(version, SequenceVersion)
        result = version.train(data, split, workers=workers)
    if isinstance(data, RaggedBackground) and isinstance(split, dict):
        lengths = np.diff(data.offsets)
        sizes = {}
        for name, subset in split.items():
            dataset_lengths = lengths[data.datasets == name]
            sizes[name] = {
                label: {
                    "subjects": subjects.size,
                    "signals": rows.size,
                    "samples": int(dataset_lengths[rows].sum()),
                }
                for label, rows, subjects in (
                    ("train", subset.train, subset.train_subjects),
                    ("validation", subset.validation, subset.validation_subjects),
                    ("test", subset.test, subset.test_subjects),
                )
            }
    else:
        assert isinstance(split, SignalSplit) and not isinstance(data, RaggedBackground)
        sizes = split.subset_sizes(data.time.size)
    write_report(
        version,
        "training",
        {
            "benchmark": benchmark.name,
            "dataset": sizes,
            **result,
        },
    )

    losses = result["losses"]
    figure = plot_loss_curves(
        losses["train"], losses["validation"], result.get("steps")
    )
    figure.savefig(version.results_dir / "loss_curve.png", dpi=150)
    if config.show_plots:
        plt.show()
    else:
        plt.close(figure)
