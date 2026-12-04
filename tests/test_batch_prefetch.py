import numpy as np
import pytest

from config import SequenceTrainingConfig
from simulation.artifact_bank import ArtifactBank, ArtifactSegment
from simulation.randomized import RandomizedSimulationConfig
from simulation.run import RunSimulationConfig
from training.background import RaggedBackground
from training.batch_prefetch import training_batches
from training.crops import BalancedCropSampler, BalancedRunCropSampler
from training.sequence_batches import BatchSimulator
from training.splits import split_signals


@pytest.mark.parametrize("multichannel", [False, True])
def test_step_batches_match_with_zero_one_and_three_workers(multichannel: bool) -> None:
    config = SequenceTrainingConfig(
        num_steps=7, batch_size=3, crop_length=32, step_seeded_batches=True,
    )
    subjects = np.repeat([2, 5, 10], 2)
    time = np.arange(80) / 8
    signals = np.sin(np.arange(subjects.size)[:, None] + time).ravel() * 1e-4
    background = RaggedBackground(
        signals=signals, offsets=np.arange(subjects.size + 1) * time.size,
        subject_numbers=subjects, datasets=np.repeat("ds007420", subjects.size),
        sampling_rate_hz=8, hbr=-signals / 2,
        run_numbers=np.ones(subjects.size, dtype=int),
        wavelengths=np.tile([760, 850], (subjects.size, 1)),
    )
    splits = {"ds007420": split_signals(subjects, 0.34, 0.33, seed=42)}
    bank = ArtifactBank(
        (ArtifactSegment(signals[:32], 16, 2, 1, 0, "S1D1"),), {2: 1}, 8,
    )
    simulator = BatchSimulator(
        background=background,
        sampler=(
            BalancedRunCropSampler(background, splits, "train", config.crop_length, 2)
            if multichannel else
            BalancedCropSampler(background, splits, "train", config.crop_length)
        ),
        config=config, rate=8, input_mode="hbo-hbr" if multichannel else "tddr-input",
        simulation_config=RandomizedSimulationConfig(),
        run_simulation=RunSimulationConfig(
            hbr_hrf=True, chromophore_artifacts=True, shared_motion=True,
        ) if multichannel else None,
        bank=None if multichannel else bank,
        bank_fraction=0.5,
    )
    expected = [
        simulator(np.random.default_rng([config.random_seed, step]))
        for step in range(1, config.num_steps + 1)
    ]
    assert not np.array_equal(expected[0][0], expected[1][0])
    for workers in (0, 1, 3):
        with training_batches(simulator, workers) as batches:
            for actual, reference in zip(batches, expected, strict=True):
                for observed, target in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(observed, target)
