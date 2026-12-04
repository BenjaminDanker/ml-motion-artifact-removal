"""Simulate and scale sequence training batches as NumPy arrays."""

from dataclasses import dataclass

import numpy as np

from config import SequenceTrainingConfig
from methods.sequence_inputs import SequenceInputMode, input_signals, scale_inputs
from simulation.artifact_bank import ArtifactBank
from simulation.randomized import RandomizedSimulationConfig, simulate_randomized
from simulation.real_artifact_simulation import simulate_with_artifact_bank
from simulation.run import RunSimulationConfig
from training.background import Background, RaggedBackground
from training.chromophores import chromophore_batch
from training.crops import BalancedCropSampler, BalancedRunCropSampler, sample_crops
from training.normalization import center_and_scale

Batch = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class BatchSimulator:
    """Hold the prepared background and simulation settings for one subset."""

    background: Background
    sampler: np.ndarray | BalancedCropSampler | BalancedRunCropSampler
    config: SequenceTrainingConfig
    rate: float
    input_mode: SequenceInputMode
    simulation_config: RandomizedSimulationConfig
    run_simulation: RunSimulationConfig | None
    bank: ArtifactBank | None
    bank_fraction: float

    def __call__(self, rng: np.random.Generator) -> Batch:
        batch_size = self.config.batch_size
        scale = self.config.scale
        if self.run_simulation is not None:
            assert isinstance(self.background, RaggedBackground)
            assert not isinstance(self.sampler, np.ndarray)
            return chromophore_batch(
                self.background, self.sampler, batch_size, scale,
                self.run_simulation, rng,
            )
        if isinstance(self.sampler, np.ndarray):
            crops = sample_crops(
                self.background.signals, self.sampler,
                self.config.crop_length, batch_size, rng,
            )
        else:
            assert isinstance(self.sampler, BalancedCropSampler)
            crops = self.sampler.sample(batch_size, rng)
        if self.bank is not None:
            simulation = simulate_with_artifact_bank(
                crops, self.rate, rng, self.simulation_config, bank=self.bank,
                fraction=self.bank_fraction,
            )
        else:
            simulation = simulate_randomized(
                crops, self.rate, rng, self.simulation_config
            )
        primary, auxiliary = input_signals(
            simulation.noisy_signals, self.rate, self.input_mode
        )
        inputs, _ = scale_inputs(primary, auxiliary, scale)
        clean, _ = center_and_scale(simulation.clean_signals, scale)
        return inputs, clean

    def for_step(self, step: int) -> Batch:
        """Simulate a batch from the training seed and one-based step."""
        return self(np.random.default_rng([self.config.random_seed, step]))
