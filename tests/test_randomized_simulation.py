from dataclasses import fields, replace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from simulation.hrf import spm_response
from simulation.randomized import RandomizedSimulationConfig, simulate_randomized


@pytest.mark.parametrize(
    "bounds",
    [
        (0, 1), (-1, 1), (2, 1), (1, np.inf), (np.inf, np.inf),
        (np.nan, 1), (1, np.nan),
    ],
)
def test_artifact_rate_scale_bounds_must_be_positive_finite_and_ordered(
    bounds: tuple[float, float],
) -> None:
    with pytest.raises(ValueError, match="Artifact rate scale bounds"):
        RandomizedSimulationConfig(artifact_rate_scale_range=bounds)


def test_default_artifact_rate_scale_preserves_seeded_simulation() -> None:
    background = np.zeros((1, 480))
    config = RandomizedSimulationConfig(
        hrf_free_fraction=1, artifact_lowpass_probability=0,
        artifact_amplitude_range_m_mm=(1, 1), spikes_per_second=0,
        shift_ramp_range_sec=(0.5, 0.5),
    )
    rng = Mock(wraps=np.random.default_rng(42))
    result = simulate_randomized(background, 8, rng, config)

    # The original seeded simulation produces one positive shift at sample 468.
    expected = np.clip((np.arange(480) - 468) / 4, 0, 1)
    np.testing.assert_array_equal(result.clean_signals, background)
    np.testing.assert_array_equal(result.noisy_signals[0], expected)
    np.testing.assert_array_equal(
        np.flatnonzero(result.artifact_event_mask[0]), np.arange(468, 473)
    )
    assert rng.random() == 0.12811363267554587
    rng.spawn.assert_not_called()


def test_seed_and_hrf_free_fraction() -> None:
    background = np.full((400, 240), 6e-5)
    config = replace(RandomizedSimulationConfig(), hrf_free_fraction=0.3)
    result = simulate_randomized(background, 8, np.random.default_rng(7), config)
    again = simulate_randomized(background, 8, np.random.default_rng(7), config)
    for field in fields(result):
        np.testing.assert_array_equal(
            getattr(result, field.name), getattr(again, field.name)
        )

    absent = result.hrf_amplitudes == 0
    assert absent.mean() == pytest.approx(0.3, abs=0.05)
    assert np.all(result.hrf_regressors[absent] == 0)
    np.testing.assert_array_equal(result.clean_signals[absent], background[absent])
    assert np.all(result.hrf_regressors[~absent].any(axis=1))


def test_unit_regressor_matches_configured_onsets() -> None:
    rate = 8
    config = RandomizedSimulationConfig(
        first_onset_range_sec=(2, 2),
        onset_spacing_range_sec=(12, 12),
        hrf_amplitude_range_m_mm=(1e-4, 1e-4),
        hrf_free_fraction=0,
    )
    background = np.ones((1, 30 * rate)) * 8e-5
    result = simulate_randomized(background, rate, np.random.default_rng(8), config)
    onsets = np.zeros(background.shape[1])
    onsets[np.array([2, 14, 26]) * rate] = 1
    kernel = spm_response(rate)
    expected = np.convolve(onsets, kernel / max(kernel))[:onsets.size]
    np.testing.assert_allclose(result.hrf_regressors[0], expected, atol=1e-15)
    np.testing.assert_allclose(result.clean_signals - background, [1e-4 * expected])


def test_lowpass_filters_only_artifacts_and_supports_short_crops() -> None:
    background = np.zeros((15, 320))
    raw_config = RandomizedSimulationConfig(artifact_lowpass_probability=0)
    filtered_config = replace(raw_config, artifact_lowpass_probability=1)
    raw = simulate_randomized(background, 8, np.random.default_rng(8), raw_config)
    filtered = simulate_randomized(background, 8, np.random.default_rng(8), filtered_config)
    np.testing.assert_array_equal(filtered.clean_signals, raw.clean_signals)
    artifacts = filtered.noisy_signals - filtered.clean_signals
    sharp = raw.noisy_signals - raw.clean_signals
    assert not np.allclose(artifacts, sharp)
    sos = butter(3, 0.5, fs=8, output="sos")
    np.testing.assert_allclose(artifacts, sosfiltfilt(sos, sharp), atol=1e-18)

    for length in (1, 5):
        short = simulate_randomized(background[:, :length], 8, np.random.default_rng(8))
        assert short.noisy_signals.shape == (15, length)
        assert np.isfinite(short.noisy_signals).all()


def test_event_mask_marks_spike_threshold_and_inclusive_shift_ramp() -> None:
    config = RandomizedSimulationConfig(
        hrf_free_fraction=1,
        artifact_lowpass_probability=0,
        artifact_amplitude_range_m_mm=(1e-4, 1e-4),
        shift_ramp_range_sec=(0.5, 0.5),
    )
    background = np.zeros((1, 80))
    rng = Mock(wraps=np.random.default_rng(2))
    rng.poisson.side_effect = [1, 0]
    spike = simulate_randomized(background, 8, rng, config)
    np.testing.assert_array_equal(
        spike.artifact_event_mask, abs(spike.noisy_signals) >= 0.05 * 1e-4
    )
    assert spike.artifact_event_mask.any() and not spike.artifact_event_mask.all()

    rng.poisson.side_effect = [0, 1]
    shift = simulate_randomized(background, 8, rng, config)
    start = np.flatnonzero(shift.noisy_signals[0])[0] - 1
    np.testing.assert_array_equal(
        np.flatnonzero(shift.artifact_event_mask[0]), np.arange(start, start + 5)
    )
    np.testing.assert_allclose(abs(shift.noisy_signals[0, start + 4:]), 1e-4)


def test_event_mask_follows_low_passed_artifacts() -> None:
    config = RandomizedSimulationConfig(
        hrf_free_fraction=1,
        artifact_lowpass_probability=1,
        artifact_amplitude_range_m_mm=(1e-4, 1e-4),
        spike_decay_range_sec=(0.1, 0.1),
        shift_ramp_range_sec=(0.25, 0.25),
    )
    background = np.zeros((1, 400))
    rng = Mock(wraps=np.random.default_rng(3))
    rng.poisson.side_effect = [1, 0]
    spike = simulate_randomized(background, 8, rng, config)
    np.testing.assert_array_equal(
        spike.artifact_event_mask, abs(spike.noisy_signals) >= 0.05 * 1e-4
    )

    rng.poisson.side_effect = [0, 1]
    shift = simulate_randomized(background, 8, rng, config)
    magnitude = abs(shift.noisy_signals[0])
    transition = (magnitude >= 0.05 * 1e-4) & (magnitude <= 0.95 * 1e-4)
    mask = shift.artifact_event_mask[0]
    # The filter spreads the 2-sample ramp; the mask covers the whole transition
    # but not the lasting offset.
    assert transition.sum() > 3 and mask[transition].all()
    after = np.arange(magnitude.size) > np.flatnonzero(mask).max()
    assert after.sum() > 20 and magnitude[after].min() > 0.95 * 1e-4
