"""Train the LSTM denoiser and save its checkpoint and subject split."""

import json
from dataclasses import asdict
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import TrainingConfig
from model.lstm_denoiser import LSTMDenoiser
from simulation.training_pairs import load_training_pairs
from training.device import select_device
from training.loops import evaluate, train_one_epoch
from training.normalization import Normalizer
from training.sliding_windows import SlidingWindowDataset, make_loader
from training.splits import save_split, split_signals
from visualization.plots import plot_loss_curves


def main(config: TrainingConfig = TrainingConfig()) -> None:
    """Train the denoiser and report training and validation losses and timings."""
    if config.num_epochs < 1:
        raise ValueError("num_epochs must be at least 1.")
    device = select_device(config.device)
    torch.manual_seed(config.random_seed)

    pairs = load_training_pairs(config.training_pairs_file)
    sampling_rate_hz = float(1 / (pairs.time[1] - pairs.time[0]))
    clean, noisy = pairs.clean_signals, pairs.noisy_signals
    n_signals, n_samples = clean.shape
    print(f"Loaded {n_signals} signals of {n_samples} samples each")

    split = split_signals(
        pairs.subject_numbers,
        config.train_fraction,
        config.val_fraction,
        config.random_seed,
    )
    normalizer = Normalizer.fit(noisy[split.train])

    def loader_for(indices: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = SlidingWindowDataset(
            normalizer.transform(clean[indices]),
            normalizer.transform(noisy[indices]),
            config.window_size,
        )
        return make_loader(
            dataset,
            config.batch_size,
            shuffle,
            config.num_workers,
            pin_memory=device.type == "cuda",
        )

    train_loader = loader_for(split.train, shuffle=True)
    validation_loader = loader_for(split.validation, shuffle=False)

    model = LSTMDenoiser(config.hidden_size).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    train_losses, validation_losses, epoch_seconds = [], [], []
    training_start = perf_counter()
    for epoch in range(1, config.num_epochs + 1):
        epoch_start = perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        validation_loss = evaluate(model, validation_loader, loss_fn, device)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        epoch_seconds.append(perf_counter() - epoch_start)
        print(
            f"Epoch {epoch}/{config.num_epochs} | train loss {train_loss:.4e} "
            f"| validation loss {validation_loss:.4e} | {epoch_seconds[-1]:.2f} s"
        )
    training_seconds = perf_counter() - training_start

    config.model_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "normalizer": asdict(normalizer),
            "hidden_size": config.hidden_size,
            "window_size": config.window_size,
            "sampling_rate_hz": sampling_rate_hz,
        },
        config.model_file,
    )
    save_split(split, config.data_split_file)

    report = {
        "device": str(device),
        "dataset": split.subset_sizes(n_samples),
        "config": asdict(config),
        "losses": {"train": train_losses, "validation": validation_losses},
        "timings": {
            "training_seconds": training_seconds,
            "epoch_seconds": epoch_seconds,
        },
    }
    config.results_dir.mkdir(parents=True, exist_ok=True)
    (config.results_dir / "training.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    loss_figure = plot_loss_curves(train_losses, validation_losses)
    loss_figure.savefig(config.results_dir / "loss_curve.png", dpi=150)

    print(
        f"Training took {training_seconds:.2f} s on {device}. "
        f"Saved {config.model_file}."
    )
    if config.show_plots:
        plt.show()
    else:
        plt.close(loss_figure)


if __name__ == "__main__":
    main()
