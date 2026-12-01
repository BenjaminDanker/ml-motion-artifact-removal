from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import gamma

from config import ArtifactConfig, HrfConfig
from simulation.hrf import simulate_hrf
from simulation.motion_artifacts import simulate_motion_artifacts
from simulation.training_pairs import (
    TrainingPairs,
    load_training_pairs,
    save_training_pairs,
)


def test_hrf_convolves_onsets_with_peak_normalized_spm_response() -> None:
    config = HrfConfig()
    sampling_rate = 10
    time = np.arange(321) / sampling_rate
    response = gamma.pdf(time, 6) - gamma.pdf(time, 16) / 6
    response *= config.amplitude / response.max()
    expected = np.zeros(600)
    expected[50:371] += response
    expected[250:571] += response

    hrf = simulate_hrf(600, sampling_rate, config)
    np.testing.assert_allclose(hrf, expected, atol=1e-20)
    assert hrf[:250].max() == pytest.approx(config.amplitude)
    assert hrf[200] < 0


def test_motion_artifacts_shape_and_seed() -> None:
    time = np.arange(160) / 8
    config = ArtifactConfig()
    artifacts, mask = simulate_motion_artifacts(time, 3, config, np.random.default_rng(42))
    same_artifacts, same_mask = simulate_motion_artifacts(
        time, 3, config, np.random.default_rng(42)
    )
    other_artifacts, _ = simulate_motion_artifacts(time, 3, config, np.random.default_rng(43))
    assert artifacts.shape == mask.shape == (160, 3)
    assert mask.dtype == bool
    assert not np.array_equal(artifacts[:, 0], artifacts[:, 1])
    assert not np.array_equal(artifacts, other_artifacts)
    np.testing.assert_array_equal(artifacts, same_artifacts)
    np.testing.assert_array_equal(mask, same_mask)


def test_motion_events_detect_individual_spikes() -> None:
    time = np.arange(160) / 8
    config = ArtifactConfig(spikes_per_channel=1, shifts_per_channel=0)
    rng = np.random.default_rng(42)
    first, _ = simulate_motion_artifacts(time, 1, config, rng)
    second, _ = simulate_motion_artifacts(time, 1, config, rng)

    artifacts, mask = simulate_motion_artifacts(
        time, 1, replace(config, spikes_per_channel=2), np.random.default_rng(42)
    )
    expected_mask = np.maximum(np.abs(first), np.abs(second)) >= 0.05 * config.amplitude
    assert expected_mask.any() and not expected_mask.all()
    np.testing.assert_array_equal(artifacts, first + second)
    np.testing.assert_array_equal(mask, expected_mask)


def test_motion_events_include_the_ramp_end_and_exclude_the_plateau() -> None:
    time = np.arange(160) / 8
    config = ArtifactConfig(
        spikes_per_channel=0, shifts_per_channel=1, shift_ramp_range_sec=(0.5, 0.5)
    )
    artifacts, mask = simulate_motion_artifacts(time, 1, config, np.random.default_rng(42))
    shift = artifacts[:, 0]
    assert shift[0] == 0
    assert abs(shift[-1]) == config.amplitude
    assert np.all(np.diff(np.abs(shift)) >= 0)
    start = np.flatnonzero(shift)[0] - 1
    end = start + 4
    np.testing.assert_array_equal(np.flatnonzero(mask[:, 0]), np.arange(start, end + 1))
    np.testing.assert_array_equal(shift[end:], shift[-1])

    config = replace(config, shifts_per_channel=0)
    artifacts, mask = simulate_motion_artifacts(time, 1, config, np.random.default_rng(42))
    assert np.all(artifacts == 0)
    assert not mask.any()


def test_training_pairs_round_trip(tmp_path: Path) -> None:
    time = np.arange(8) / 4
    clean = np.arange(24, dtype=float).reshape(3, 8)
    original = TrainingPairs(
        time=time,
        clean_signals=clean,
        noisy_signals=clean + 1,
        artifact_event_mask=clean % 3 == 0,
        subject_numbers=np.array([2, 2, 10]),
        run_numbers=np.array([1, 1, 2]),
        channel_numbers=np.array([1, 2, 1]),
    )
    path = tmp_path / "training_pairs.npz"
    save_training_pairs(original, path)
    loaded = load_training_pairs(path)
    assert loaded.artifact_event_mask.dtype == bool
    for field in fields(TrainingPairs):
        np.testing.assert_array_equal(getattr(loaded, field.name), getattr(original, field.name))
