"""Training and evaluation loops."""

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch and return the mean loss per sample."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for noisy_windows, clean_targets in loader:
        noisy_windows = noisy_windows.to(device, non_blocking=True)
        clean_targets = clean_targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss = loss_fn(model(noisy_windows), clean_targets)
        loss.backward()
        optimizer.step()

        batch_size = clean_targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> float:
    """Return mean loss per sample given a mean-reduced loss function."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    for noisy_windows, clean_targets in loader:
        noisy_windows = noisy_windows.to(device, non_blocking=True)
        clean_targets = clean_targets.to(device, non_blocking=True)
        batch_size = clean_targets.size(0)
        total_loss += loss_fn(model(noisy_windows), clean_targets).item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples
