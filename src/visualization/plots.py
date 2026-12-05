"""Figures for preparation, training, and denoising results."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _shade_events(
    ax: Axes, time: np.ndarray, event_mask: np.ndarray, label: str = "Artifact events"
) -> None:
    """Shade contiguous runs of event samples, including single samples."""
    edges = np.concatenate((time[:1], (time[:-1] + time[1:]) / 2, time[-1:]))
    bounds = np.flatnonzero(np.diff(event_mask, prepend=False, append=False))
    for index, (start, end) in enumerate(bounds.reshape(-1, 2)):
        ax.axvspan(
            edges[start],
            edges[end],
            color="tab:orange",
            alpha=0.2,
            label=label if index == 0 else None,
        )


def plot_example_run(
    time: np.ndarray,
    resting_hbo: np.ndarray,
    hrf: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    artifact_event_mask: np.ndarray,
    subject_number: int,
    run_number: int,
) -> Figure:
    """Plot the four components of the first surviving channel in a run."""
    figure, axes = plt.subplots(4, 1, sharex=True, layout="constrained")
    figure.suptitle(f"Subject {subject_number}, run {run_number}, channel 1")
    panels = (
        (resting_hbo, "Resting HbO"),
        (hrf, "Simulated HRF"),
        (clean, "Clean (rest + HRF)"),
        (noisy, "Noisy (clean + motion artifacts)"),
    )
    for ax, (signal, title) in zip(axes, panels):
        ax.plot(time, signal)
        ax.set_title(title)
        ax.set_ylabel("HbO (M·mm)")
    _shade_events(axes[-1], time, artifact_event_mask)
    if artifact_event_mask.any():
        axes[-1].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    return figure


def plot_loss_curves(
    train_losses: list[float],
    validation_losses: list[float],
    steps: list[int] | None = None,
) -> Figure:
    """Plot the training and validation losses over epochs or steps."""
    positions = range(1, len(train_losses) + 1) if steps is None else steps
    figure, ax = plt.subplots(layout="constrained")
    ax.plot(positions, train_losses, label="Train")
    ax.plot(positions, validation_losses, label="Validation")
    ax.set(
        xlabel="Epoch" if steps is None else "Step",
        ylabel="MSE loss (normalized units)" if steps is None else "Offset-free MSE",
        title="Training and validation",
    )
    ax.legend()
    return figure


def plot_denoising_example(
    time: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    artifact_event_mask: np.ndarray,
    method_label: str,
) -> Figure:
    """Compare signals from a held-out test subject."""
    figure, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(time, noisy, label="Noisy", alpha=0.7)
    ax.plot(time, clean, label="Clean (ground truth)", alpha=0.7)
    ax.plot(time, denoised, label=f"Denoised ({method_label})", linewidth=2)
    _shade_events(ax, time, artifact_event_mask)
    ax.set(
        xlabel="Time (s)",
        ylabel="HbO (M·mm)",
        title="Example from a held-out test subject",
    )
    ax.legend()
    ax.grid(True)
    return figure


def plot_motion_example(
    time: np.ndarray,
    reference: np.ndarray,
    denoised: np.ndarray,
    movement: np.ndarray,
    title: str,
    method_label: str,
    *, baseline_aligned: np.ndarray | None = None,
) -> Figure:
    """Plot a real-motion channel and shade its movement windows."""
    figure, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(time, reference, label="Low-pass reference", alpha=0.7)
    ax.plot(time, denoised, label=f"Denoised ({method_label})", linewidth=2)
    if baseline_aligned is not None:
        ax.plot(time, baseline_aligned, label="Denoised, baseline aligned", linewidth=2)
    _shade_events(ax, time, movement, "Movement windows")
    ax.set(xlabel="Time (s)", ylabel="HbO (M·mm)", title=title)
    ax.legend()
    ax.grid(True)
    return figure


def plot_recording_denoising(
    time: np.ndarray,
    preprocessed_hbo: np.ndarray,
    denoised_hbo: np.ndarray,
    channel_labels: np.ndarray,
    method_label: str,
    *, channel: int | None = None,
) -> Figure:
    """Compare the inputs and outputs for the channel with the largest RMS change."""
    if channel is None:
        channel = int(np.argmax(np.mean((denoised_hbo - preprocessed_hbo) ** 2, axis=0)))
    figure, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    ax.plot(time, preprocessed_hbo[:, channel], label="Preprocessed", alpha=0.7)
    ax.plot(time, denoised_hbo[:, channel], label=f"Denoised ({method_label})", linewidth=2)
    ax.set(
        xlabel="Time (s)", ylabel="HbO (M·mm)", title=f"Channel {channel_labels[channel]}"
    )
    ax.legend()
    ax.grid(True)
    return figure
