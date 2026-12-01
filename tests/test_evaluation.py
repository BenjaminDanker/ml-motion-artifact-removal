import numpy as np
import pytest
import torch
from torch import nn

from evaluation.inference import denoise_signals
from evaluation.metrics import compute_metrics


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


def test_metrics_skip_the_unpredicted_prefix_and_average_pearson_by_signal() -> None:
    clean = np.array([[500, 0, 1, 2], [-500, 100, 101, 102]])
    noisy = np.array([[0, 2, 3, 4], [0, 102, 101, 100]])
    denoised = clean.copy()
    denoised[:, 0] = 0
    metrics = compute_metrics(noisy, denoised, clean, 1, np.zeros_like(clean, dtype=bool))
    assert metrics["noisy_rmse_m_mm"] == pytest.approx(np.sqrt(20 / 6))
    assert metrics["denoised_rmse_m_mm"] == 0
    assert metrics["relative_rmse_reduction_percent"] == 100
    assert metrics["denoised_mean_pearson_r"] == pytest.approx(1)
    assert metrics["noisy_mean_pearson_r"] == pytest.approx(0)


def test_metrics_partition_full_windows_at_and_after_events() -> None:
    clean = np.zeros((2, 7))
    noisy = np.array([[99, 99, 2, 1, 4, 6, 8], [99, 99, 3, 5, 7, 10, 12]])
    denoised = np.array([[99, 99, 1, 1, 2, 3, 4], [99, 99, 3, 5, 7, 5, 6]])
    mask = np.zeros_like(clean, dtype=bool)
    mask[0, [0, 4]] = True
    mask[1, 5] = True

    metrics = compute_metrics(noisy, denoised, clean, 2, mask)

    assert metrics["noisy_rmse_m_mm"] == pytest.approx(np.sqrt(448 / 10))
    assert metrics["denoised_rmse_m_mm"] == pytest.approx(np.sqrt(175 / 10))
    near = {
        "sample_fraction": 6 / 10,
        "noisy_rmse_m_mm": np.sqrt(364 / 6),
        "denoised_rmse_m_mm": np.sqrt(91 / 6),
        "relative_rmse_reduction_percent": 50,
    }
    away = {
        "sample_fraction": 4 / 10,
        "noisy_rmse_m_mm": np.sqrt(84 / 4),
        "denoised_rmse_m_mm": np.sqrt(84 / 4),
        "relative_rmse_reduction_percent": 0,
    }
    assert metrics["near_artifacts"] == pytest.approx(near)
    assert metrics["away_from_artifacts"] == pytest.approx(away)


def test_metrics_handle_empty_regions_and_undefined_values() -> None:
    clean = np.ones((2, 3))
    metrics = compute_metrics(clean, clean, clean, 0, np.zeros_like(clean, dtype=bool))
    assert metrics["relative_rmse_reduction_percent"] is None
    assert metrics["noisy_mean_pearson_r"] is None
    assert metrics["denoised_mean_pearson_r"] is None
    assert metrics["near_artifacts"] == {
        "sample_fraction": 0,
        "noisy_rmse_m_mm": None,
        "denoised_rmse_m_mm": None,
        "relative_rmse_reduction_percent": None,
    }
    assert metrics["away_from_artifacts"] == {
        "sample_fraction": 1,
        "noisy_rmse_m_mm": 0,
        "denoised_rmse_m_mm": 0,
        "relative_rmse_reduction_percent": None,
    }
