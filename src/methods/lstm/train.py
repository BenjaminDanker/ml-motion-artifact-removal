"""Fit the last-sample LSTM and save its checkpoint."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import LSTMTrainingConfig
from methods.base import TrainingResult
from methods.lstm.model import LSTMDenoiser
from simulation.training_pairs import TrainingPairs
from training.device import select_device
from training.loops import evaluate, train_one_epoch
from training.normalization import Normalizer
from training.sliding_windows import SlidingWindowDataset, make_loader
from training.splits import SignalSplit


def train(
    pairs: TrainingPairs,
    split: SignalSplit,
    config: LSTMTrainingConfig,
    checkpoint_file: Path,
) -> TrainingResult:
    """Train the LSTM and return its losses and timings."""
    if config.num_epochs < 1:
        raise ValueError("num_epochs must be at least 1.")
    device = select_device(config.device)
    torch.manual_seed(config.random_seed)

    sampling_rate_hz = float(1 / (pairs.time[1] - pairs.time[0]))
    clean, noisy = pairs.clean_signals, pairs.noisy_signals
    n_signals, n_samples = clean.shape
    print(f"Loaded {n_signals} signals of {n_samples} samples each")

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

    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "normalizer": asdict(normalizer),
            "hidden_size": config.hidden_size,
            "window_size": config.window_size,
            "sampling_rate_hz": sampling_rate_hz,
            "train_subjects": sorted(int(subject) for subject in split.train_subjects),
        },
        checkpoint_file,
    )

    print(
        f"Training took {training_seconds:.2f} s on {device}. "
        f"Saved {checkpoint_file}."
    )
    return {
        "device": str(device),
        "losses": {"train": train_losses, "validation": validation_losses},
        "timings": {
            "training_seconds": training_seconds,
            "epoch_seconds": epoch_seconds,
        },
    }
