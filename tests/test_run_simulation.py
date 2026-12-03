from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from benchmark.settings import BENCHMARK_V3
from preprocessing import hemoglobin
from preprocessing.hemoglobin import od_to_hemoglobin_matrix
from simulation.randomized import simulate_randomized
from simulation.run import BROAD_MOTION, RunSimulationConfig, simulate_run
from simulation.run_motion import _event_channels


def test_run_simulation_defaults_preserve_legacy_arrays_and_rng() -> None:
    background = np.arange(1200).reshape(3, 400) * 1e-8
    rng = np.random.default_rng(173)
    legacy_rng = np.random.default_rng(173)
    legacy = simulate_randomized(background, 8, legacy_rng)
    result = simulate_run(background, 8, rng)
    for name, expected in vars(legacy).items():
        np.testing.assert_array_equal(getattr(result.hbo, name), expected)
    assert rng.bit_generator.state == legacy_rng.bit_generator.state
    assert result.hbr is None
    # HbO artifacts without HbR ones would leave HbR looking perfectly clean.
    with pytest.raises(ValueError, match="chromophore_artifacts"):
        simulate_run(background, 8, np.random.default_rng(173), background_hbr=background)


def test_benchmark_v3_uses_recording_wavelengths_without_advancing_rng() -> None:
    config = BENCHMARK_V3.simulation
    assert config.artifact_wavelength_pairs == ()
    assert config.artifact_wavelength_ratio_range == (0.8, 1.25)
    wavelengths = (690, 830)
    background = np.random.default_rng(432).normal(0, 1e-5, (5, 701))
    rng = Mock(wraps=np.random.default_rng(104))
    baseline = simulate_run(
        background, BENCHMARK_V3.sampling_rate_hz, rng, config,
        background_hbr=background * 0.5, wavelengths=wavelengths,
    )
    rng.spawn.assert_not_called()
    equivalent = simulate_run(
        background, BENCHMARK_V3.sampling_rate_hz, np.random.default_rng(104),
        replace(config, artifact_wavelength_pairs=(wavelengths,)),
        background_hbr=background * 0.5,
    )
    for chromophore in ("hbo", "hbr"):
        for key, values in vars(getattr(baseline, chromophore)).items():
            assert values.tobytes() == getattr(
                getattr(equivalent, chromophore), key
            ).tobytes()


def test_artifact_wavelength_pair_is_drawn_once_per_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    convert = Mock(wraps=hemoglobin.od_to_hemoglobin_matrix)
    monkeypatch.setattr(hemoglobin, "od_to_hemoglobin_matrix", convert)
    background = np.zeros((4, 800))
    ratio = 0.85
    config = replace(
        BROAD_MOTION, artifact_wavelength_ratio_range=(ratio, ratio),
        hrf_free_fraction=1,
    )
    rng = np.random.default_rng(29)
    for _ in range(8):
        result = simulate_run(background, 8, rng, config, background_hbr=background)
        (pair,), _ = convert.call_args
        oxy, deoxy = od_to_hemoglobin_matrix(pair) @ [1, ratio]
        assert result.hbr is not None and result.hbo.artifact_event_mask.any()
        np.testing.assert_allclose(
            result.hbr.noisy_signals, result.hbo.noisy_signals * (deoxy / oxy),
            atol=1e-18,
        )
    assert convert.call_count == 8
    assert {call.args[0] for call in convert.call_args_list} == set(
        config.artifact_wavelength_pairs
    )


@pytest.mark.parametrize("shared_motion", [False, True])
def test_artifact_density_increases_spike_and_shift_counts(
    shared_motion: bool,
) -> None:
    background = np.zeros((4, 480))
    config = replace(
        BROAD_MOTION, shared_motion=shared_motion,
        artifact_lowpass_probability=0,
    )
    totals = []
    for scale in (1, 5):
        settings = replace(config, artifact_rate_scale_range=(scale, scale))
        counts = []
        for seed in range(40):
            generator = np.random.default_rng(seed)
            rng = Mock(wraps=generator)

            def count_events(mean: float) -> int:
                count = generator.poisson(mean)
                counts.append(count)
                return count

            rng.poisson.side_effect = count_events
            simulate_run(
                background, 8, rng, settings, background_hbr=background,
            )
        totals.append(np.asarray(counts).reshape(40, 2, -1).sum(axis=(0, 2)))

    assert np.all(totals[1] > 3 * totals[0])


def test_broad_simulation_generates_both_relative_motion_signs() -> None:
    background = np.zeros((4, 240))
    config = replace(BROAD_MOTION, hrf_free_fraction=1, shifts_per_second=0)
    rng = Mock(wraps=np.random.default_rng(10))
    rng.poisson.side_effect = lambda mean: int(mean > 0)
    signs = set()
    for _ in range(30):
        result = simulate_run(background, 8, rng, config, background_hbr=background)
        assert result.hbr is not None
        products = result.hbo.noisy_signals * result.hbr.noisy_signals
        event_signs = np.sign(products[result.hbo.artifact_event_mask])
        assert np.unique(event_signs).size == 1
        signs.update(event_signs)
    assert signs == {-1, 1}


def test_hbr_hrf_has_a_per_row_ratio_and_delay() -> None:
    rate = 8
    hbo = np.zeros((256, 40 * rate))
    hbr = np.full_like(hbo, 1e-5)
    config = RunSimulationConfig(
        hbr_hrf=True, hrf_free_fraction=0,
        first_onset_range_sec=(2, 2), onset_spacing_range_sec=(50, 50),
        spikes_per_second=0, shifts_per_second=0,
    )
    result = simulate_run(hbo, rate, np.random.default_rng(42), config, background_hbr=hbr)
    assert result.hbr is not None
    ratios = result.hbr.hrf_amplitudes / result.hbo.hrf_amplitudes
    assert np.all((-0.5 <= ratios) & (ratios <= -0.2))
    assert ratios.std() > 0.08
    time = np.arange(hbo.shape[1]) / rate
    first, second = (
        item.hrf_regressors @ time / item.hrf_regressors.sum(axis=1)
        for item in (result.hbo, result.hbr)
    )
    delays = second - first
    assert np.all((0 <= delays) & (delays <= 1))
    assert delays.std() > 0.25
    np.testing.assert_allclose(
        result.hbr.clean_signals - hbr,
        result.hbr.hrf_amplitudes[:, None] * result.hbr.hrf_regressors,
        atol=1e-21,
    )
    zero_delay = simulate_run(
        hbo, rate, np.random.default_rng(42),
        replace(config, hbr_delay_range_sec=(0, 0)), background_hbr=hbr,
    )
    assert zero_delay.hbr is not None
    np.testing.assert_array_equal(
        zero_delay.hbr.hrf_regressors, zero_delay.hbo.hrf_regressors
    )


@pytest.mark.parametrize("ratio", [0.85, 1, 1.2])
def test_od_artifact_amplitudes_map_through_the_extinction_coefficients(
    ratio: float,
) -> None:
    rate = 8
    background = np.zeros((1000, 80))
    config = RunSimulationConfig(
        hrf_free_fraction=1, chromophore_artifacts=True,
        artifact_lowpass_probability=0, shift_ramp_range_sec=(1 / rate, 1 / rate),
        artifact_wavelength_ratio_range=(ratio, ratio), spikes_per_second=0,
    )
    rng = Mock(wraps=np.random.default_rng(20))
    rng.poisson.side_effect = lambda mean: int(mean > 0)
    wavelengths = (690, 830)
    result = simulate_run(
        background, rate, rng, config,
        background_hbr=background, wavelengths=wavelengths,
    )
    assert result.hbr is not None
    conversion = od_to_hemoglobin_matrix(wavelengths)
    oxy, deoxy = conversion @ [1, ratio]
    np.testing.assert_allclose(
        result.hbr.noisy_signals, result.hbo.noisy_signals * (deoxy / oxy),
        rtol=1e-13, atol=0,
    )
    peaks = abs(result.hbo.noisy_signals[:, -1])
    unscaled = peaks[peaks != 0] * abs(conversion[0].sum() / oxy)
    low, high = config.artifact_amplitude_range_m_mm
    assert low <= unscaled.min() < 1.02 * low
    assert 0.98 * high < unscaled.max() <= high
    assert np.exp(np.log(unscaled).mean()) == pytest.approx((low * high) ** 0.5, rel=0.06)


@pytest.mark.parametrize("local_fraction", [0, 0.3, 1])
def test_run_event_rate_and_gains(local_fraction: float) -> None:
    channels, per_channel = 31, 4000
    config = RunSimulationConfig(
        shared_motion=True, local_event_fraction=local_fraction,
        shared_active_probability=0.7,
    )
    counts = np.zeros(channels, dtype=int)
    sizes, shared_gains, local_gains = [], [], []
    for rows, event_gains, jitter, shared in _event_channels(
        channels, per_channel, config, np.random.default_rng(19), 8
    ):
        counts[rows] += 1
        sizes.append(rows.size)
        (shared_gains if shared else local_gains).extend(event_gains)
        if shared and rows.size:
            assert np.abs(event_gains).max() == 1
        assert np.all((0 <= jitter) & (jitter <= round(config.shared_delay_max_sec * 8)))
        assert shared or rows.size == 1
    np.testing.assert_allclose(counts, per_channel, rtol=0.06)
    if local_fraction == 0:
        assert np.mean(sizes) / channels == pytest.approx(0.7, abs=0.01)
    else:
        assert np.mean(np.asarray(sizes) == 1) == pytest.approx(local_fraction, abs=0.02)
    if local_gains:
        assert set(np.abs(local_gains)) == {1.0}
    if shared_gains:
        values = np.asarray(shared_gains)
        low, high = config.shared_gain_range
        assert (values > 0).mean() == pytest.approx(
            config.shared_positive_probability, abs=0.01
        )
        assert np.all((low <= abs(values)) & (abs(values) <= high))


def test_shared_events_reach_every_channel_by_default() -> None:
    config = RunSimulationConfig(shared_motion=True, local_event_fraction=0)
    for rows, _, _, shared in _event_channels(9, 3, config, np.random.default_rng(2), 8):
        assert shared and rows.size == 9


@pytest.mark.parametrize("family", ["spike", "shift"])
def test_shared_events_have_one_shape_and_at_most_one_sample_of_jitter(
    family: str,
) -> None:
    background = np.zeros((60, 100))
    rate = 8
    config = RunSimulationConfig(
        hrf_free_fraction=1, shared_motion=True, local_event_fraction=0,
        shared_active_probability=0.5, shared_width_scale_range=(1, 1),
        shared_delay_max_sec=1 / 8,
        artifact_lowpass_probability=0, spikes_per_second=(family == "spike"),
        shifts_per_second=(family == "shift"),
    )
    rng = Mock(wraps=np.random.default_rng(6))
    rng.poisson.side_effect = lambda mean: int(mean > 0)
    shared = simulate_run(background, rate, rng, config).hbo
    active = shared.artifact_event_mask.any(axis=1)
    assert 0 < active.sum() < len(active)
    starts = shared.artifact_event_mask[active].argmax(axis=1)
    assert np.ptp(starts) == 1
    traces = abs(shared.noisy_signals[active])
    for start in np.unique(starts):
        selected = traces[starts == start]
        normalized = selected / selected.max(axis=1, keepdims=True)
        np.testing.assert_allclose(normalized, np.broadcast_to(normalized[0], selected.shape))

    local = simulate_run(
        background, rate, rng, replace(config, local_event_fraction=1)
    ).hbo
    assert local.artifact_event_mask.any(axis=1).sum() == 1


def test_two_chromophore_motion_filters_both_and_accepts_slow_short_blocks() -> None:
    background = np.zeros((12, 180))
    config = RunSimulationConfig(
        hrf_free_fraction=1, chromophore_artifacts=True, shared_motion=True,
        artifact_lowpass_probability=0,
    )
    raw, filtered = (
        simulate_run(
            background, 8, np.random.default_rng(6), config_variant,
            background_hbr=background,
        )
        for config_variant in (config, replace(config, artifact_lowpass_probability=1))
    )
    sos = butter(3, 0.5, fs=8, output="sos")
    for chromophore in ("hbo", "hbr"):
        noisy = getattr(raw, chromophore).noisy_signals
        actual = getattr(filtered, chromophore).noisy_signals
        np.testing.assert_allclose(actual, sosfiltfilt(sos, noisy), atol=1e-18)
        assert not np.allclose(actual, noisy)
    slow = simulate_run(
        background[:, :1], 0.02, np.random.default_rng(5),
        replace(config, hrf_free_fraction=0, hbr_hrf=True, artifact_lowpass_probability=1),
        background_hbr=background[:, :1],
    )
    assert np.isfinite(slow.hbo.noisy_signals).all()
    assert np.isfinite(slow.hbr.noisy_signals).all()


def test_shared_shift_ramps_vary_per_channel_within_bounds() -> None:
    rate, channels = 8, 40
    config = RunSimulationConfig(
        hrf_free_fraction=1, shared_motion=True, local_event_fraction=0,
        artifact_lowpass_probability=0, spikes_per_second=0, shifts_per_second=1,
        shift_ramp_range_sec=(1, 1),
    )
    rng = Mock(wraps=np.random.default_rng(4))
    rng.poisson.side_effect = lambda mean: int(mean > 0)
    motion = simulate_run(np.zeros((channels, 400)), rate, rng, config).hbo
    rows = motion.noisy_signals / motion.noisy_signals[:, -1:]
    # A ramp's first sample is 0, so it starts one sample before the first rise.
    starts = (rows > 0).argmax(axis=1) - 1
    ramps = (rows >= 1 - 1e-12).argmax(axis=1) - starts
    assert np.ptp(starts) > 0 and starts.max() - starts.min() <= config.shared_delay_max_sec * rate
    low, high = config.shared_width_scale_range
    assert np.ptp(ramps) > 0
    assert np.all((ramps >= np.floor(low * rate + 0.5)) & (ramps <= np.floor(high * rate + 0.5)))
