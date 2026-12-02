"""Train a learned method version on its prepared subject split."""

from __future__ import annotations

from typing import TYPE_CHECKING

from methods.base import Version

if TYPE_CHECKING:
    from benchmark.settings import BenchmarkConfig


def main(version: Version, benchmark: BenchmarkConfig | None = None) -> None:
    """Fit learned versions and leave classical methods untouched."""
    config = version.training
    if config is None:
        print(f"{version.name}: nothing to train.")
        return

    import matplotlib.pyplot as plt

    from benchmark.settings import BENCHMARK_V1
    from pipelines.prepared_data import load_prepared_data
    from pipelines.reporting import write_report
    from visualization.plots import plot_loss_curves

    data, split = load_prepared_data(version)
    benchmark = benchmark or BENCHMARK_V1
    benchmark.check_split(
        version.preparation.paths.raw_data_dir,
        (*split.train_subjects, *split.validation_subjects),
    )
    result = version.train(data, split)
    write_report(
        version,
        "training",
        {
            "benchmark": benchmark.name,
            "dataset": split.subset_sizes(data.time.size),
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
