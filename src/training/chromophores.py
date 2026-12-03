"""Simulate and scale HbO/HbR crops for sequence training."""

import numpy as np

from simulation.run import RunSimulationConfig, simulate_run
from training.background import RaggedBackground
from training.crops import BalancedCropSampler, BalancedRunCropSampler
from training.normalization import center_and_scale


def chromophore_batch(
    background: RaggedBackground,
    sampler: BalancedCropSampler | BalancedRunCropSampler,
    batch_size: int,
    scale: float,
    config: RunSimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate and scale a batch of independent crops or run crops."""
    assert background.hbr is not None and background.wavelengths is not None
    rows, indices = sampler.sample_indices(batch_size, rng)
    hbo, hbr = background.signals[indices], background.hbr[indices]
    wavelengths = background.wavelengths[rows]
    noisy = np.empty((*hbo.shape[:-1], 2, hbo.shape[-1]))
    clean = np.empty_like(noisy)
    if isinstance(sampler, BalancedRunCropSampler):
        groups = [(index, pair[0]) for index, pair in enumerate(wavelengths)]
    elif (
        config.shared_motion or config.artifact_wavelength_pairs
        or config.artifact_rate_scale_range != (1.0, 1.0)
    ):
        # Each independently sampled crop is a separate simulation.
        groups = [
            (slice(index, index + 1), pair)
            for index, pair in enumerate(wavelengths)
        ]
    else:
        # Batch independent rows recorded at the same wavelengths.
        pairs, inverse = np.unique(wavelengths, axis=0, return_inverse=True)
        groups = [(inverse == index, pair) for index, pair in enumerate(pairs)]
    for selection, pair in groups:
        first, second = map(float, pair)
        simulation = simulate_run(
            hbo[selection], background.sampling_rate_hz, rng, config,
            background_hbr=hbr[selection], wavelengths=(first, second),
        )
        assert simulation.hbr is not None
        noisy[selection] = np.stack(
            (simulation.hbo.noisy_signals, simulation.hbr.noisy_signals), axis=-2
        )
        clean[selection] = np.stack(
            (simulation.hbo.clean_signals, simulation.hbr.clean_signals), axis=-2
        )

    inputs, _ = center_and_scale(noisy, scale)
    targets, _ = center_and_scale(clean, scale)
    return inputs, targets
