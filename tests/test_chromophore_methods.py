import numpy as np
import pytest

from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2, BenchmarkConfig
from methods.registry import REGISTRY
from pipelines import evaluate_denoiser
from preprocessing.hemoglobin import od_to_hemoglobin_matrix


def test_cbsi_formula_and_constant_channels() -> None:
    hbo = np.array([[3, 2, -1, 1], [2, 2, 2, 2], [-1, 1, 2, 1]], dtype=float)
    hbr = np.array([[1, -1, 0, 2], [1, 2, 3, 4], [1, 1, 1, 1]], dtype=float)
    alpha = hbo[0].std() / hbr[0].std()
    expected = (hbo[0] - alpha * hbr[0]) / 2

    version = REGISTRY.lookup("cbsi_v1")
    method = version.load(version.evaluation)
    corrected_hbo, corrected_hbr = method.denoise_run(
        hbo, hbr, np.array(["S1D1", "S2D1", "S1D2"]), 8
    )

    np.testing.assert_allclose(corrected_hbo[0], expected)
    np.testing.assert_allclose(corrected_hbr[0], -expected / alpha)
    np.testing.assert_array_equal(corrected_hbo[1:], hbo[1:])
    np.testing.assert_array_equal(corrected_hbr[1:], hbr[1:])


def test_tpca_converts_wavelengths_and_corrects_shared_motion() -> None:
    # Use a nonstandard, decreasing pair to exercise wavelength ordering.
    wavelengths = (830.0, 690.0)
    matrix = od_to_hemoglobin_matrix(wavelengths)
    samples = np.arange(512)
    phase = np.arange(6).reshape(3, 2, 1)
    quiet = 0.01 * np.sin(0.1 * samples + phase)
    od = quiet.copy()
    for channel in range(3):
        od[channel, :, 170 + channel:260] += np.array([10, 8])[:, None]
        sign = -1 if channel == 1 else 1
        od[channel, :, 320:365] += sign * np.array([10, 6])[:, None]
    labels = np.array(["S2D3", "S1D1", "S1D2"])

    version = REGISTRY.lookup("pca_v1")
    method = version.load(version.evaluation)

    def correct(optical_density: np.ndarray) -> np.ndarray:
        hbo, hbr = (matrix @ optical_density).transpose(1, 0, 2)
        return np.stack(
            method.denoise_run(hbo, hbr, labels, 8, wavelengths=np.array(wavelengths)),
            axis=1,
        )

    np.testing.assert_allclose(correct(quiet), matrix @ quiet, rtol=1e-14, atol=1e-19)
    corrected = correct(od)
    assert corrected.shape == od.shape
    assert np.isfinite(corrected).all()
    before = np.linalg.norm(matrix @ (od - quiet))
    assert np.linalg.norm(corrected - matrix @ quiet) < 0.2 * before


@pytest.mark.parametrize("benchmark", [BENCHMARK_V1, BENCHMARK_V2])
@pytest.mark.parametrize("name", ["cbsi_v1", "pca_v1", "lstm_v7", "unet_v7", "mcunet_v1"])
def test_benchmarks_without_hbr_fail_before_loading(
    name: str, benchmark: BenchmarkConfig,
) -> None:
    version = REGISTRY.lookup(name)
    with pytest.raises(ValueError, match=f"requires HbR, which {benchmark.name}.*benchmark_v3"):
        evaluate_denoiser.main(version, benchmark)
