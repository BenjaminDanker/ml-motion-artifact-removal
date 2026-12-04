import json
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from config import (
    ArtifactBankConfig,
    LSTMTrainingConfig,
    PathsConfig,
    PreprocessingConfig,
    SequenceTrainingConfig,
)
from methods.base import Version
from methods.registry import REGISTRY, VersionRegistry
from methods.sequence import SequenceVersion
from pipelines.reporting import write_report
from simulation.run import BROAD_MOTION, RunSimulationConfig

ORIGINAL_VERSIONS = tuple(
    version for version in REGISTRY.versions() if not version.name.endswith("-sc")
)


def test_registry_contains_versions_with_the_same_background_preprocessing() -> None:
    versions = ORIGINAL_VERSIONS
    assert {version.name: version.trainable for version in versions} == {
        "lstm_v1_last-sample": True,
        "lstm_v2_bidirectional-60s": True,
        "lstm_v3_two-datasets": True,
        "lstm_v4_real-artifacts": True,
        "lstm_v5_tddr-first": True,
        "lstm_v6_tddr-input": True,
        "lstm_v7_hbo-hbr": True,
        "lstm_v8_long-cosine": True,
        "lstm_v9_hbo-hbr-long": True,
        "lstm_v10_gated": False,
        "unet_v1_residual-60s": True,
        "unet_v2_two-datasets": True,
        "unet_v3_real-artifacts": True,
        "unet_v4_windowed": False,
        "unet_v5_tddr-first": True,
        "unet_v6_tddr-input": True,
        "unet_v7_hbo-hbr": True,
        "unet_v8_transformer-bottleneck": True,
        "unet_v9_long-cosine": True,
        "unet_v10_hbo-hbr-long": True,
        "unet_v11_tddr-first-long": True,
        "unet_v12_gated": False,
        "unet_v13_hbo-hbr-gated": False,
        "unet_v14_hbo-hbr-broad": True,
        "unet_v15_hbo-hbr-broad-gated": False,
        "unet_v16_hbo-hbr-dense": True,
        "unet_v17_hbo-hbr-dense-gated": False,
        "unet_v18_hbo-hbr-dense-transformer": True,
        "unet_v19_hbo-hbr-dense-transformer-gated": False,
        "mcunet_v1_channel-attention": True,
        "mcunet_v2_channel-attention-dense": True,
        "mcunet_v3_channel-attention-dense-gated": False,
        "mcunet_v4_channel-attention-imu-clean": True,
        "mcunet_v5_channel-attention-imu-clean-gated": False,
        "mcunet_v6_channel-attention-sensor-checked": True,
        "mcunet_v7_channel-attention-sensor-checked-gated": False,
        "transformer_v1_patch-encoder": True,
        "transformer_v2_patch-encoder-gated": False,
        "transformer_v3_gpt2-frozen": True,
        "transformer_v4_gpt2-frozen-gated": False,
        "transformer_v5_roberta-frozen": True,
        "transformer_v6_roberta-frozen-gated": False,
        "tddr_v1_cedalion": False,
        "splinesg_v1_cedalion": False,
        "wavelet_v1_cedalion": False,
        "none_v1_uncorrected": False,
        "cbsi_v1_correlation": False,
        "pca_v1_tpca": False,
    }
    assert tuple(dict.fromkeys(version.family for version in versions)) == (
        "lstm", "unet", "mcunet", "transformer", "tddr", "splinesg",
        "wavelet", "cbsi", "pca", "none",
    )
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
        assert version.legacy_background
        assert version.background_datasets == ("ds007420",)
    spline = REGISTRY.lookup("splinesg_v1")
    assert spline.spline_p == PreprocessingConfig.spline_p
    assert spline.spline_frame_size_sec == PreprocessingConfig.spline_frame_size_sec


def test_sequence_versions_opt_in_to_output_postprocessing() -> None:
    enabled = {
        "lstm_v10_gated", "unet_v12_gated", "unet_v13_hbo-hbr-gated",
        "unet_v15_hbo-hbr-broad-gated", "unet_v17_hbo-hbr-dense-gated",
        "unet_v19_hbo-hbr-dense-transformer-gated",
        "mcunet_v3_channel-attention-dense-gated",
        "mcunet_v5_channel-attention-imu-clean-gated",
        "mcunet_v7_channel-attention-sensor-checked-gated",
        "transformer_v2_patch-encoder-gated", "transformer_v4_gpt2-frozen-gated",
        "transformer_v6_roberta-frozen-gated",
    }
    assert {
        version.name: (version.output_low_pass_hz, version.motion_gate)
        for version in ORIGINAL_VERSIONS
        if isinstance(version, SequenceVersion)
        and (version.output_low_pass_hz is not None or version.motion_gate is not None)
    } == dict.fromkeys(enabled, (0.5, 1.0))


def test_existing_version_report_settings(tmp_path: Path) -> None:
    snapshot = {}
    for version in ORIGINAL_VERSIONS:
        if isinstance(version, SequenceVersion) and version.imu_require_sensor:
            continue
        if isinstance(version.training, LSTMTrainingConfig):
            version = replace(version, training=replace(version.training, num_workers=1))
        paths = PathsConfig(results_root=tmp_path)
        version = replace(version, preparation=replace(version.preparation, paths=paths))
        write_report(version, "settings", {})
        report = json.loads((version.results_dir / "settings.json").read_text())
        settings = report["settings"]
        settings["preparation"].pop("paths")
        snapshot[version.name] = settings
    fingerprint = sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    assert fingerprint == (
        "0cf7dac8b4890636a82b43679a2d2a9a3d62b946536ddb2d895fa6eadf8fa0a2"
    )


def test_imu_clean_versions_keep_the_dense_recipe() -> None:
    base = REGISTRY.lookup("mcunet_v2")
    clean = REGISTRY.lookup("mcunet_v4")
    gated = REGISTRY.lookup("mcunet_v5")
    assert clean == replace(
        base, name=clean.name, imu_clean_background=True,
        background_datasets=("ds007420", "ds006377", "rest_movie_working_memory"),
    )
    assert gated == replace(
        REGISTRY.lookup("mcunet_v3"), name=gated.name,
        checkpoint_source=clean.name, imu_clean_background=True,
        background_datasets=clean.background_datasets,
    )


def test_sensor_checked_versions_keep_the_imu_clean_recipe() -> None:
    base = REGISTRY.lookup("mcunet_v4")
    gated_base = REGISTRY.lookup("mcunet_v5")
    checked = REGISTRY.lookup("mcunet_v6")
    gated = REGISTRY.lookup("mcunet_v7")
    assert checked == replace(
        base, name=checked.name, imu_require_sensor=True,
        training=replace(base.training, step_seeded_batches=True),
    )
    assert gated == replace(
        gated_base, name=gated.name, checkpoint_source=checked.name,
        imu_require_sensor=True,
    )


def test_broad_and_dense_hbo_hbr_unet_training_settings() -> None:
    original, broad = REGISTRY.lookup("unet_v10"), REGISTRY.lookup("unet_v14")
    broad_training = RunSimulationConfig(
        hbr_hrf=True, chromophore_artifacts=True,
        artifact_lowpass_probability=original.training.artifact_lowpass_probability,
        artifact_wavelength_pairs=BROAD_MOTION.artifact_wavelength_pairs,
        artifact_wavelength_ratio_range=BROAD_MOTION.artifact_wavelength_ratio_range,
    )
    assert broad == replace(original, name=broad.name, run_simulation=broad_training)
    dense = REGISTRY.lookup("unet_v16")
    dense_training = replace(broad_training, artifact_rate_scale_range=(0.5, 5.0))
    shared_training = replace(dense_training, shared_motion=True)
    assert dense == replace(broad, name=dense.name, run_simulation=dense_training)
    assert {
        version.name: version.run_simulation
        for version in ORIGINAL_VERSIONS
        if isinstance(version, SequenceVersion) and version.run_simulation is not None
    } == {
        "unet_v14_hbo-hbr-broad": broad_training,
        "unet_v15_hbo-hbr-broad-gated": broad_training,
        "unet_v16_hbo-hbr-dense": dense_training,
        "unet_v17_hbo-hbr-dense-gated": dense_training,
        "unet_v18_hbo-hbr-dense-transformer": dense_training,
        "unet_v19_hbo-hbr-dense-transformer-gated": dense_training,
        "mcunet_v2_channel-attention-dense": shared_training,
        "mcunet_v3_channel-attention-dense-gated": shared_training,
        "mcunet_v4_channel-attention-imu-clean": shared_training,
        "mcunet_v5_channel-attention-imu-clean-gated": shared_training,
        "mcunet_v6_channel-attention-sensor-checked": shared_training,
        "mcunet_v7_channel-attention-sensor-checked-gated": shared_training,
        "transformer_v1_patch-encoder": dense_training,
        "transformer_v2_patch-encoder-gated": dense_training,
        "transformer_v3_gpt2-frozen": dense_training,
        "transformer_v4_gpt2-frozen-gated": dense_training,
        "transformer_v5_roberta-frozen": dense_training,
        "transformer_v6_roberta-frozen-gated": dense_training,
    }


@pytest.mark.parametrize(("name", "learning_rate", "batch_size", "channels"), [
    ("unet_v18", 1e-3, 64, None),
    ("mcunet_v2", 1e-3, 4, 16),
    ("transformer_v1", 5e-4, 64, None),
    ("transformer_v3", 1e-4, 64, None),
    ("transformer_v5", 1e-4, 64, None),
])
def test_new_attention_versions_use_the_dense_training_recipe(
    name: str, learning_rate: float, batch_size: int, channels: int | None,
) -> None:
    dense, version = REGISTRY.lookup("unet_v16"), REGISTRY.lookup(name)
    assert version.training == replace(
        dense.training, learning_rate=learning_rate, batch_size=batch_size,
    )
    assert version.background_datasets == dense.background_datasets
    assert version.input_mode == dense.input_mode
    assert version.windowed_inference == dense.windowed_inference
    assert version.channels_per_crop == channels


def test_unet_v1_through_v17_settings_fingerprint(
    version_at: Callable[[str], Version],
) -> None:
    snapshot = {}
    for number in range(1, 18):
        version = version_at(f"unet_v{number}")
        assert isinstance(version, SequenceVersion)
        write_report(version, "settings", {})
        report = json.loads((version.results_dir / "settings.json").read_text())
        settings = report["settings"]
        settings["preparation"].pop("paths")
        factory, model_settings = version.model_spec()
        snapshot[version.name] = [settings, [factory.__name__, model_settings]]
    fingerprint = sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    expected = "f4de6ad838f4edb85699e4f0c5d20d90000b8389f7245955b3657018a8dd286b"
    assert fingerprint == expected


@pytest.mark.parametrize(("old", "new"), [("lstm_v2", "lstm_v3"), ("unet_v1", "unet_v2")])
def test_two_dataset_versions_change_only_training_length_and_background(
    old: str, new: str,
) -> None:
    original, version = REGISTRY.lookup(old), REGISTRY.lookup(new)
    assert version == replace(
        original, name=version.name, legacy_background=False,
        training=replace(original.training, num_steps=24000),
        background_datasets=("ds007420", "ds006377"),
    )
    assert version.background_weights is None


@pytest.mark.parametrize(("old", "new"), [("lstm_v3", "lstm_v4"), ("unet_v2", "unet_v3")])
def test_real_artifact_versions_only_enable_the_bank(old: str, new: str) -> None:
    original, version = REGISTRY.lookup(old), REGISTRY.lookup(new)
    assert original.artifact_bank is None
    assert version == replace(
        original, name=version.name, artifact_bank=ArtifactBankConfig()
    )


@pytest.mark.parametrize(("base", "name", "mode", "windowed"), [
    ("lstm_v3", "lstm_v5", "tddr-first", False),
    ("lstm_v3", "lstm_v6", "tddr-input", False),
    ("unet_v2", "unet_v5", "tddr-first", True),
    ("unet_v2", "unet_v6", "tddr-input", True),
])
def test_hybrid_versions_keep_their_base_training_settings(
    base: str, name: str, mode: str, windowed: bool,
) -> None:
    original, version = REGISTRY.lookup(base), REGISTRY.lookup(name)
    assert version == replace(
        original, name=version.name, input_mode=mode, windowed_inference=windowed
    )
    assert original.input_channels == 1
    assert version.input_channels == (2 if mode == "tddr-input" else 1)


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


def test_registry_prefix_does_not_stop_inside_a_version_number() -> None:
    assert REGISTRY.lookup("unet_v1").name == "unet_v1_residual-60s"
    assert REGISTRY.lookup("unet_v10").name == "unet_v10_hbo-hbr-long"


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


def test_wavelet_reduces_spike_and_corrects_rows_independently() -> None:
    rate = 8
    time = np.arange(800) / rate
    smooth = 30e-6 * np.sin(2 * np.pi * 0.15 * time)
    spike = 500e-6 * ((time >= 50) & (time < 50.5))
    noisy = np.stack((smooth + spike, -2 * (smooth + spike)))
    version = REGISTRY.lookup("wavelet_v1_cedalion")
    denoiser = version.load(version.evaluation)
    denoised = denoiser.denoise(noisy, rate)

    assert denoised.shape == noisy.shape
    assert np.isfinite(denoised).all()
    np.testing.assert_array_equal(denoised[:1], denoiser.denoise(noisy[:1], rate))
    near = np.abs(time - 50) <= 2
    before = np.max(np.abs(noisy[0, near] - smooth[near]))
    after = np.max(np.abs(denoised[0, near] - smooth[near]))
    assert after < 0.5 * before
