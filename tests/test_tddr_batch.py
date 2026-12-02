import numpy as np
import pytest

from methods.registry import REGISTRY
from methods.tddr.batch import tddr_batch


@pytest.mark.parametrize(("length", "rate"), [(512, 8.719), (13, 8)])
def test_batched_tddr_matches_cedalion(length: int, rate: float) -> None:
    time = np.arange(length) / rate
    smooth = 40e-6 * np.sin(2 * np.pi * 0.17 * time)
    spikes = smooth.copy()
    spikes[length // 3] += 600e-6
    spikes[2 * length // 3] -= 400e-6
    shift = smooth + 250e-6 * (np.arange(length) >= length // 2)
    noise = np.random.default_rng(28).normal(0, 80e-6, length)
    signals = np.stack((
        smooth, spikes, shift, noise, np.full(length, -30e-6),
        20e-6 + 3e-13 * np.sin(time), 1e-11 * np.arange(length),
    ))
    version = REGISTRY.lookup("tddr_v1")
    reference = version.load(version.evaluation).denoise(signals, rate)
    original = signals.copy()
    actual = tddr_batch(signals, rate)
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0)
    np.testing.assert_array_equal(signals, original)


@pytest.mark.parametrize("length", [1, 12])
def test_batched_tddr_passes_through_rows_shorter_than_filter_padding(
    length: int,
) -> None:
    signals = np.arange(2 * length, dtype=float).reshape(2, length)
    np.testing.assert_array_equal(tddr_batch(signals, 8), signals)
