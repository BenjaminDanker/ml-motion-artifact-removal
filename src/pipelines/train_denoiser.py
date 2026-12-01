"""Train a learned method version on its prepared subject split."""

from methods.base import Version


def main(version: Version) -> None:
    """Fit learned versions and leave classical methods untouched."""
    config = version.training
    if config is None:
        print(f"{version.name}: nothing to train.")
        return

    import matplotlib.pyplot as plt

    from pipelines.prepared_data import load_prepared_data
    from pipelines.reporting import write_report
    from visualization.plots import plot_loss_curves

    pairs, split = load_prepared_data(version)
    result = version.train(pairs, split)
    write_report(
        version,
        "training",
        {"dataset": split.subset_sizes(pairs.time.size), **result},
    )

    losses = result["losses"]
    figure = plot_loss_curves(losses["train"], losses["validation"])
    figure.savefig(version.results_dir / "loss_curve.png", dpi=150)
    if config.show_plots:
        plt.show()
    else:
        plt.close(figure)
