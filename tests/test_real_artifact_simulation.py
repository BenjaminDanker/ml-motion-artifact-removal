from dataclasses import fields, replace
from unittest.mock import Mock, call

import numpy as np
import pytest

from simulation.artifact_bank import ArtifactBank, ArtifactSegment
from simulation.randomized import (
    RandomizedSimulation,
    RandomizedSimulationConfig,
    simulate_randomized,
)
from simulation.real_artifact_simulation import simulate_with_artifact_bank


@pytest.fixture
def bank() -> ArtifactBank:
    segment = ArtifactSegment(np.array([2, 4, -3, 6, 1]), 3, 170, 1, 0, "S1D1")
    return ArtifactBank((segment,), {170: 1}, 8)


@pytest.mark.parametrize(
    ("start", "sign", "scale"),
    [(-4, 1, 1), (-2, -1, 1.5), (2, 1, 0.6), (5, -1, 2)],
)
def test_bank_insertion_clips_and_holds_offset(
    bank: ArtifactBank, start: int, sign: int, scale: float,
) -> None:
    config = RandomizedSimulationConfig(hrf_free_fraction=1)
    background = np.zeros((1, 6))
    rng = Mock(wraps=np.random.default_rng(3))
    rng.poisson.side_effect = [0, 0, 1]
    rng.integers.side_effect = [0, 0, start]
    rng.choice.return_value = sign
    rng.uniform.side_effect = [np.zeros(1), np.log(scale)]
    result = simulate_with_artifact_bank(background, 8, rng, config, bank=bank)

    duration = background.shape[1] / 8
    for draw, rate in zip(
        rng.poisson.call_args_list, (1 / 60, 1 / 120, 1 / 40), strict=True
    ):
        assert draw.args == (pytest.approx(duration * rate),)
    assert rng.integers.call_args == call(-4, 6)
    assert rng.choice.call_args == call((-1, 1))
    assert rng.uniform.call_args == call(np.log(0.5), np.log(2))

    offsets = np.arange(6) - start
    values = bank.segments[0].samples
    expected = np.where(offsets < 0, 0, values[np.clip(offsets, 0, 4)])
    np.testing.assert_allclose(result.noisy_signals[0], sign * scale * expected)
    np.testing.assert_array_equal(
        result.artifact_event_mask[0], (offsets >= 0) & (offsets < 3)
    )


def test_bank_sign_amplitude_and_position_vary_deterministically() -> None:
    segment = ArtifactSegment(np.ones(3), 3, 170, 1, 0, "S1D1")
    bank = ArtifactBank((segment,), {170: 1}, 8)
    rows = 1024
    background = np.zeros((rows, 16))
    config = RandomizedSimulationConfig(hrf_free_fraction=1)

    def simulate(seed: int) -> RandomizedSimulation:
        rng = Mock(wraps=np.random.default_rng(seed))
        rng.poisson.side_effect = [0] * (rows * 2) + [1] * rows
        return simulate_with_artifact_bank(background, 8, rng, config, bank=bank)

    result, repeated = simulate(5), simulate(5)
    np.testing.assert_array_equal(result.noisy_signals, repeated.noisy_signals)
    np.testing.assert_array_equal(
        result.artifact_event_mask, repeated.artifact_event_mask
    )
    scales = result.noisy_signals[:, -1]
    assert (scales < 0).mean() == pytest.approx(0.5, abs=0.06)
    np.testing.assert_array_less(0.5, abs(scales))
    np.testing.assert_array_less(abs(scales), 2)
    assert np.unique(scales).size == rows
    assert set(np.argmax(result.artifact_event_mask, axis=1)) == set(range(16))
    assert set(result.artifact_event_mask.sum(axis=1)) == {1, 2, 3}


def test_bank_only_simulation_does_not_apply_the_synthetic_filter(
    bank: ArtifactBank,
) -> None:
    config = RandomizedSimulationConfig(hrf_free_fraction=1)
    rng = Mock(wraps=np.random.default_rng(3))
    rng.poisson.side_effect = [0, 0, 1]
    result = simulate_with_artifact_bank(
        np.zeros((1, 20)), 1, rng, config,
        bank=replace(bank, sampling_rate_hz=1), fraction=1,
    )
    assert result.noisy_signals.any()
    assert rng.poisson.call_args_list == [call(0), call(0), call(1)]


def test_bank_and_synthetic_events_use_one_log_uniform_rate_scale(
    bank: ArtifactBank,
) -> None:
    config = RandomizedSimulationConfig(
        hrf_free_fraction=1, artifact_rate_scale_range=(2, 8),
    )
    rng = Mock(wraps=np.random.default_rng(3))
    rng.uniform.side_effect = [np.log(4), np.zeros(1)]
    rng.poisson.return_value = 0
    simulate_with_artifact_bank(np.zeros((1, 480)), 8, rng, config, bank=bank)

    assert rng.uniform.call_args_list == [
        call(np.log(2), np.log(8)),
        call(*config.hrf_amplitude_range_m_mm, size=1),
    ]
    assert rng.poisson.call_args_list == [call(4), call(2), call(6)]


@pytest.mark.parametrize("with_bank", [False, True])
def test_without_bank_events_simulation_and_rng_are_bit_identical(
    bank: ArtifactBank, with_bank: bool,
) -> None:
    background = np.arange(64 * 240).reshape(64, 240) * 1e-8
    config = RandomizedSimulationConfig(artifact_lowpass_probability=0.5)
    original_rng, actual_rng = np.random.default_rng(42), np.random.default_rng(42)
    expected = simulate_randomized(background, 8, original_rng, config)
    result = simulate_with_artifact_bank(
        background, 8, actual_rng, config,
        bank=bank if with_bank else None, fraction=0 if with_bank else 0.5,
    )
    for field in fields(result):
        actual_bytes = getattr(result, field.name).tobytes()
        expected_bytes = getattr(expected, field.name).tobytes()
        assert actual_bytes == expected_bytes
    assert actual_rng.bit_generator.state == original_rng.bit_generator.state
