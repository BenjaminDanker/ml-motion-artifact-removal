"""Train sequence models on freshly simulated crops of resting signals."""

from collections.abc import Callable
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NotRequired, TypedDict

import numpy as np
import torch
from torch import nn

from config import SequenceTrainingConfig
from methods.base import TrainingResult
from methods.sequence import ModelSettings
from methods.sequence_inputs import (
    SequenceInputMode,
    input_signals,
    scale_inputs,
)
from simulation.artifact_bank import ArtifactBank
from simulation.randomized import RandomizedSimulationConfig, simulate_randomized
from simulation.real_artifact_simulation import simulate_with_artifact_bank
from simulation.run import RunSimulationConfig
from training.background import Background, RaggedBackground
from training.chromophores import chromophore_batch
from training.crops import BalancedCropSampler, BalancedRunCropSampler
from training.device import select_device
from training.normalization import center_and_scale
from training.schedules import warmup_cosine_rate
from training.splits import PreparedSplit, SignalSplit


class SequenceCheckpoint(TypedDict):
    """Saved sequence weights, architecture, and training data settings."""

    model_state: dict[str, torch.Tensor]
    model_settings: ModelSettings
    scale: float
    crop_length: int
    sampling_rate_hz: float
    input_mode: NotRequired[SequenceInputMode]
    train_subjects: NotRequired[list[int]]
    train_subjects_by_dataset: NotRequired[dict[str, list[int]]]
    artifact_bank_subjects: NotRequired[dict[str, list[int]]]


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


def demeaned_mse(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Measure squared error after removing its mean from each crop."""
    error = prediction - target
    return (error - error.mean(dim=-1, keepdim=True)).square().mean()


def chromophore_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sum the offset-free mean squared errors of the chromophores."""
    return demeaned_mse(prediction, target) * prediction.shape[-2]


def _check_split(split: SignalSplit, *, allow_missing_rows: bool = False) -> None:
    """Require each subset to contain exactly the rows of its own subjects."""
    assigned = np.concatenate(
        (split.train_subjects, split.validation_subjects, split.test_subjects)
    )
    subjects = np.unique(split.signal_subjects)
    expected_subjects = np.unique(assigned) if allow_missing_rows else subjects
    if (
        not np.array_equal(np.sort(assigned), expected_subjects)
        or not np.isin(subjects, assigned).all()
    ):
        raise ValueError("The split must assign every subject to one subset.")
    for rows, subset_subjects in (
        (split.train, split.train_subjects),
        (split.validation, split.validation_subjects),
        (split.test, split.test_subjects),
    ):
        expected = np.flatnonzero(
            np.isin(split.signal_subjects, subset_subjects)
        )
        if (
            not (rows.size or allow_missing_rows)
            or not np.array_equal(np.sort(rows), expected)
        ):
            raise ValueError("Split rows must match their assigned subjects.")


@torch.no_grad()
def _validation_loss(
    model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> float:
    model.eval()
    if loss_fn is None:
        loss_fn = demeaned_mse
    losses = [loss_fn(model(x), y).item() for x, y in batches]
    return sum(losses) / len(losses)


def train(
    background: Background,
    split: PreparedSplit,
    config: SequenceTrainingConfig,
    model_factory: Callable[..., nn.Module],
    model_settings: ModelSettings,
    checkpoint_file: Path,
    *,
    input_mode: SequenceInputMode = "noisy",
    channels_per_crop: int | None = None,
    dataset_weights: tuple[float, ...] | None = None,
    artifact_banks: dict[str, ArtifactBank] | None = None,
    artifact_bank_fraction: float = 0.5,
    run_simulation: RunSimulationConfig | None = None,
) -> TrainingResult:
    """Fit a sequence model and keep the best validation weights."""
    if min(
        config.num_steps,
        config.batch_size,
        config.validation_interval,
        config.validation_batches,
    ) < 1:
        raise ValueError("Step, batch and validation counts must be positive.")
    if not isfinite(config.scale) or config.scale <= 0:
        raise ValueError("Sequence scaling requires a finite, positive scale.")
    warmup = config.cosine_warmup_steps
    if warmup is not None and (
        warmup < 0 or max(1, warmup) >= config.num_steps
        or not isfinite(config.learning_rate)
        or not 0 < config.cosine_min_learning_rate <= config.learning_rate
    ):
        raise ValueError(
            "Cosine decay needs valid learning rates and steps after warm-up."
        )

    both = input_mode == "hbo-hbr"
    if run_simulation is not None and not both:
        raise ValueError("Run simulation settings require HbO and HbR.")
    if both and (
        not isinstance(background, RaggedBackground) or background.hbr is None
        or background.wavelengths is None
    ):
        raise ValueError("Prepare a ragged background with HbR and wavelengths first.")
    if channels_per_crop is not None and not both:
        raise ValueError("Multichannel crops require HbO and HbR.")
    loss_fn = chromophore_mse if both else demeaned_mse
    validate = partial(_validation_loss, loss_fn=loss_fn) if both else _validation_loss
    samplers: dict[str, BalancedCropSampler | BalancedRunCropSampler] = {}
    skipped_runs: dict[str, dict[str, int]] = {}
    if isinstance(background, RaggedBackground) and isinstance(split, dict):
        for subset in split.values():
            _check_split(subset, allow_missing_rows=True)
        for name in ("train", "validation"):
            if channels_per_crop is None:
                samplers[name] = BalancedCropSampler(
                    background, split, name, config.crop_length, dataset_weights
                )
            else:
                sampler = BalancedRunCropSampler(
                    background, split, name, config.crop_length, channels_per_crop,
                    dataset_weights,
                )
                samplers[name] = sampler
                skipped_runs[name] = sampler.skipped_runs
                for dataset, count in sampler.skipped_runs.items():
                    print(
                        f"{dataset} {name}: skipped {count} runs with fewer than "
                        f"{channels_per_crop} surviving channels."
                    )
        rate = background.sampling_rate_hz
    elif (
        isinstance(split, SignalSplit) and not isinstance(background, RaggedBackground)
    ):
        if not 1 <= config.crop_length <= background.signals.shape[1]:
            raise ValueError("Each crop must fit within a background row.")
        if not np.array_equal(background.subject_numbers, split.signal_subjects):
            raise ValueError("Split rows must match their assigned subjects.")
        _check_split(split)
        rate = float(1 / (background.time[1] - background.time[0]))
    else:
        raise ValueError("Background and split formats differ.")
    simulation_config = RandomizedSimulationConfig(
        artifact_lowpass_probability=config.artifact_lowpass_probability
    )
    chromophore_config = run_simulation
    if both and chromophore_config is None:
        chromophore_config = RunSimulationConfig(
            hbr_hrf=True, chromophore_artifacts=True,
            shared_motion=channels_per_crop is not None,
            artifact_lowpass_probability=config.artifact_lowpass_probability,
        )
    start = perf_counter()
    device = select_device(config.device)
    torch.manual_seed(config.random_seed)
    model = model_factory(**model_settings)
    load_pretrained = getattr(model, "load_pretrained", None)
    if load_pretrained is not None:
        load_pretrained()
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    def batch(
        subset: str, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if chromophore_config is not None:
            assert isinstance(background, RaggedBackground)
            inputs, clean = chromophore_batch(
                background, samplers[subset], config.batch_size, config.scale,
                chromophore_config, rng,
            )
            return (
                torch.from_numpy(inputs).to(device),
                torch.from_numpy(clean).to(device),
            )
        if isinstance(split, SignalSplit):
            crops = sample_crops(
                background.signals, getattr(split, subset),
                config.crop_length, config.batch_size, rng,
            )
        else:
            sampler = samplers[subset]
            assert isinstance(sampler, BalancedCropSampler)
            crops = sampler.sample(config.batch_size, rng)
        if artifact_banks:
            simulation = simulate_with_artifact_bank(
                crops, rate, rng, simulation_config, bank=artifact_banks[subset],
                fraction=artifact_bank_fraction,
            )
        else:
            simulation = simulate_randomized(crops, rate, rng, simulation_config)
        primary, auxiliary = input_signals(
            simulation.noisy_signals, rate, input_mode
        )
        inputs, _ = scale_inputs(primary, auxiliary, config.scale)
        clean, _ = center_and_scale(simulation.clean_signals, config.scale)
        return (
            torch.from_numpy(inputs).to(device),
            torch.from_numpy(clean).to(device),
        )

    train_rng = np.random.default_rng(config.random_seed)
    validation_rng = np.random.default_rng(config.validation_seed)
    validation = [
        batch("validation", validation_rng)
        for _ in range(config.validation_batches)
    ]

    best_loss, best_step, best_state = float("inf"), 0, None
    steps, train_losses, validation_losses, check_seconds = [], [], [], []
    loss_sum = 0.0
    check_start = perf_counter()
    model.train()
    for step in range(1, config.num_steps + 1):
        inputs, clean = batch("train", train_rng)
        if warmup is not None:
            optimizer.param_groups[0]["lr"] = warmup_cosine_rate(
                step, config.num_steps, warmup,
                config.learning_rate, config.cosine_min_learning_rate,
            )
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), clean)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()

        if step % config.validation_interval and step != config.num_steps:
            continue
        train_loss = loss_sum / (step - (steps[-1] if steps else 0))
        validation_loss = validate(model, validation)
        if not isfinite(train_loss) or not isfinite(validation_loss):
            raise FloatingPointError(f"Non-finite loss at step {step}.")
        if validation_loss < best_loss:
            best_loss, best_step = validation_loss, step
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        steps.append(step)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        check_seconds.append(perf_counter() - check_start)
        print(
            f"Step {step}/{config.num_steps} | train loss {train_loss:.4e} "
            f"| validation loss {validation_loss:.4e} "
            f"| {check_seconds[-1]:.2f} s"
        )
        loss_sum = 0.0
        check_start = perf_counter()
        model.train()

    assert best_state is not None  # At least the final step is checked.
    checkpoint = SequenceCheckpoint(
        model_state=best_state,
        model_settings=model_settings,
        scale=config.scale,
        crop_length=config.crop_length,
        sampling_rate_hz=rate,
        input_mode=input_mode,
    )
    if isinstance(split, SignalSplit):
        checkpoint["train_subjects"] = sorted(map(int, split.train_subjects))
    else:
        checkpoint["train_subjects_by_dataset"] = {
            name: sorted(map(int, subset.train_subjects))
            for name, subset in split.items()
        }
    if artifact_banks:
        checkpoint["artifact_bank_subjects"] = {
            name: list(bank.subjects) for name, bank in artifact_banks.items()
        }
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint_file.parent) as directory:
        temporary_path = Path(directory) / checkpoint_file.name
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_file)

    training_seconds = perf_counter() - start
    print(
        f"Training took {training_seconds:.2f} s on {device}. "
        f"Saved the weights from step {best_step} to {checkpoint_file}."
    )
    result = TrainingResult(
        device=str(device),
        losses={"train": train_losses, "validation": validation_losses},
        steps=steps,
        best_step=best_step,
        timings={
            "training_seconds": training_seconds,
            "check_seconds": check_seconds,
        },
    )
    if skipped_runs:
        result["skipped_runs"] = skipped_runs
    return result
