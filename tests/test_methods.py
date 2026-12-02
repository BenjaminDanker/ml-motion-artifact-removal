from dataclasses import replace

import numpy as np
import pytest

from config import LSTMTrainingConfig, PreprocessingConfig, SequenceTrainingConfig
from methods.registry import REGISTRY, VersionRegistry


def test_registry_contains_six_versions_with_the_same_background_preprocessing() -> None:
    versions = REGISTRY.versions()
    assert {version.name: version.trainable for version in versions} == {
        "lstm_v1_last-sample": True,
        "lstm_v2_bidirectional-60s": True,
        "unet_v1_residual-60s": True,
        "tddr_v1_cedalion": False,
        "splinesg_v1_cedalion": False,
        "none_v1_uncorrected": False,
    }
    assert len({version.preparation for version in versions}) == 1
    assert all(version.preparation.preprocessing.apply_splinesg for version in versions)
    legacy = REGISTRY.lookup("lstm_v1")
    assert legacy.training == LSTMTrainingConfig()
    assert legacy.training_data_file == legacy.training_pairs_file
    assert [v.name for v in versions if v.denoising.preprocessing.apply_splinesg] == [
        legacy.name
    ]
    for name in ("lstm_v2", "unet_v1"):
        version = REGISTRY.lookup(name)
        assert version.training == SequenceTrainingConfig()
        assert version.training_data_file.name == "background.npz"
    spline = REGISTRY.lookup("splinesg_v1")
    assert spline.spline_p == PreprocessingConfig.spline_p
    assert spline.spline_frame_size_sec == PreprocessingConfig.spline_frame_size_sec


@pytest.mark.parametrize(
    "name",
    [
        "LSTM_v1_last-sample",
        "lstm_last-sample",
        "lstm_v1_last_sample",
        "lstm_v1_last--sample",
        "lstm_v1_last-sample-",
        "lstm_v1_last-sample\n",
    ],
)
def test_registry_rejects_invalid_names(name: str) -> None:
    version = replace(REGISTRY.lookup("lstm_v1"), name=name)
    with pytest.raises(ValueError, match="Invalid version name"):
        VersionRegistry([version])


def test_registry_rejects_duplicate_names_and_wrong_family() -> None:
    version = REGISTRY.lookup("lstm_v1")
    registry = VersionRegistry([version])
    with pytest.raises(ValueError, match="Duplicate version name"):
        registry.register(version)
    with pytest.raises(ValueError, match="does not match family"):
        registry.register(replace(version, family="tddr"))


def test_registry_uses_exact_names_or_unambiguous_prefixes() -> None:
    first = REGISTRY.lookup("lstm_v1")
    second = replace(first, name="lstm_v1_last-sample-faster")
    registry = VersionRegistry([first, second])
    assert registry.lookup(first.name) is first
    assert registry.lookup("lstm_v1_last-sample-f") is second
    with pytest.raises(ValueError, match="Ambiguous version prefix") as ambiguous:
        registry.lookup("lstm_v1")
    with pytest.raises(ValueError, match="Unknown version") as unknown:
        registry.lookup("lstm_v2")
    for error in (ambiguous, unknown):
        assert "Known versions" in str(error.value)
        assert first.name in str(error.value) and second.name in str(error.value)


@pytest.mark.parametrize("name", ["tddr_v1", "splinesg_v1", "none_v1"])
def test_classical_methods_correct_hbo_rows_independently(name: str) -> None:
    rate = 8
    time = np.arange(800) / rate
    smooth = 30e-6 * np.sin(2 * np.pi * 0.15 * time)
    shifted = smooth + 300e-6 * (time >= 50)
    noisy = np.stack((shifted, -2 * shifted))
    version = REGISTRY.lookup(name)
    denoiser = version.load(version.evaluation)
    denoised = denoiser.denoise(noisy, rate)

    assert denoised.shape == noisy.shape
    assert np.isfinite(denoised).all()
    np.testing.assert_array_equal(denoised[:1], denoiser.denoise(noisy[:1], rate))
    if version.family == "none":
        np.testing.assert_array_equal(denoised, noisy)
    else:
        before = denoised[0, 50:350].mean()
        after = denoised[0, 450:750].mean()
        assert abs(after - before) < 0.1 * 300e-6
        assert np.max(np.abs(denoised)) < 1e-3
        assert np.ptp(denoised[0, 50:350]) > 1e-5
