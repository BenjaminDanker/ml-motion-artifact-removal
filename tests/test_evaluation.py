import numpy as np
import pytest
import torch
from torch import nn

from evaluation.inference import denoise_signals
from evaluation.metrics import dilate_events, score_simulated


def test_denoise_preserves_prefix_and_predicts_remaining_samples() -> None:
    class AddOne(nn.Module):
        def forward(self, windows: torch.Tensor) -> torch.Tensor:
            return windows[:, -1, 0] + 1

    noisy = np.arange(14, dtype=np.float32).reshape(2, 7)
    denoised = denoise_signals(
        AddOne(), noisy, window_size=3, batch_size=2, device=torch.device("cpu")
    )
    assert denoised.shape == noisy.shape
    np.testing.assert_array_equal(denoised[:, :2], noisy[:, :2])
    np.testing.assert_array_equal(denoised[:, 2:], noisy[:, 2:] + 1)


def test_offset_free_error_ignores_separate_signal_baselines() -> None:
    time = np.arange(10, dtype=float)
    clean = np.stack((time, time**2))
    output = clean + [[19], [-100]]
    near = np.zeros_like(clean, dtype=bool)
    near[:, :3] = True
    scores = score_simulated(output, clean, near, np.zeros_like(clean), np.zeros(2))

    assert scores["offset_free_rmse_m_mm"] == 0
    assert scores["near_artifacts_rmse_m_mm"] == 0
    assert scores["away_from_artifacts_rmse_m_mm"] == 0
    assert scores["shape_pearson_r"] == pytest.approx(1)
    assert scores["hrf_amplitude_error_fraction"] is None


def test_dilation_counts_prior_events_when_scoring_starts() -> None:
    events = np.zeros((2, 8), dtype=bool)
    events[0, [0, 4]] = True
    events[1, 5] = True
    near = dilate_events(events, 2)[:, 2:]
    np.testing.assert_array_equal(np.flatnonzero(near[0]), [0, 2, 3, 4])
    np.testing.assert_array_equal(np.flatnonzero(near[1]), [3, 4, 5])


def test_hrf_amplitude_error_fits_and_removes_polynomial_drift() -> None:
    time = np.linspace(-1, 1, 80)
    regressor = np.stack((np.exp(-20 * time**2), np.zeros_like(time)))
    amplitude = np.array([75e-6, 0])
    hrf = amplitude[:, None] * regressor
    clean = hrf + 1e-5 * time**3
    drift = 0.0004 + time * 1e-4 - time**2 * 2e-4
    near = np.zeros_like(clean, dtype=bool)

    perfect = score_simulated(clean + drift, clean, near, regressor, amplitude)
    scaled = score_simulated(clean - 0.4 * hrf + drift, clean, near, regressor, amplitude)
    assert perfect["hrf_amplitude_rmse_m_mm"] == pytest.approx(0, abs=1e-18)
    assert scaled["hrf_amplitude_rmse_m_mm"] == pytest.approx(0.4 * amplitude[0])
    assert scaled["hrf_amplitude_error_fraction"] == pytest.approx(0.4)
    assert scaled["near_artifacts_rmse_m_mm"] is None
