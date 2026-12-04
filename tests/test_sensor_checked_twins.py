import sys
from dataclasses import replace

import pytest

import main as cli
from config import SequenceTrainingConfig
from methods.registry import REGISTRY
from methods.sensor_checked import sensor_checked_twins
from methods.sequence import SequenceVersion
from pipelines import train_denoiser

DATASETS = ("ds007420", "ds006377", "rest_movie_working_memory")
SKIPPED = {
    "lstm_v1_last-sample",
    "mcunet_v2_channel-attention-dense",
    "mcunet_v3_channel-attention-dense-gated",
    "mcunet_v4_channel-attention-imu-clean",
    "mcunet_v5_channel-attention-imu-clean-gated",
    "mcunet_v6_channel-attention-sensor-checked",
    "mcunet_v7_channel-attention-sensor-checked-gated",
    "tddr_v1_cedalion",
    "splinesg_v1_cedalion",
    "wavelet_v1_cedalion",
    "cbsi_v1_correlation",
    "pca_v1_tpca",
    "none_v1_uncorrected",
}


def test_sensor_checked_twins_keep_their_original_recipes() -> None:
    versions = {version.name: version for version in REGISTRY.versions()}
    twins = {name for name in versions if name.endswith("-sc")}
    originals = versions.keys() - twins
    assert twins == {f"{name}-sc" for name in originals - SKIPPED}
    reference = REGISTRY.lookup("mcunet_v6")
    assert isinstance(reference, SequenceVersion)
    assert reference.background_datasets == DATASETS
    for name in twins:
        original = versions[name.removesuffix("-sc")]
        twin = versions[name]
        assert isinstance(original, SequenceVersion)
        assert isinstance(twin, SequenceVersion)
        assert original.background_weights is None
        source = original.checkpoint_source
        training = original.training
        if training is not None:
            assert not training.step_seeded_batches
            training = replace(training, step_seeded_batches=True)
        assert twin == replace(
            original,
            name=name,
            training=training,
            checkpoint_source=f"{source}-sc" if source else None,
            background_datasets=DATASETS,
            legacy_background=False,
            imu_clean_background=True,
            imu_require_sensor=True,
        )
        assert twin.uses_ragged_background
        assert twin.trainable == original.trainable
        assert twin.processed_dir == original.processed_dir.with_name(name)
        assert twin.results_dir == original.results_dir.with_name(name)
        assert twin.training_data_file.parent == twin.processed_dir
        assert twin.data_split_file.parent == twin.processed_dir
        checkpoint = versions[f"{source}-sc"] if source else twin
        assert checkpoint.trainable
        assert isinstance(checkpoint.training, SequenceTrainingConfig)
        assert checkpoint.training.step_seeded_batches
        assert twin.checkpoint_file == checkpoint.results_dir / "model.pt"


@pytest.mark.parametrize(("datasets", "weights", "expected"), [
    (("ds006377", "ds007420"), (1.0, 3.0), (3.0, 1.0, 2.0)),
    (("ds007420",), (2.0,), (2.0, 2.0, 2.0)),
])
def test_twin_keeps_explicit_weights_by_dataset(
    datasets: tuple[str, ...],
    weights: tuple[float, ...],
    expected: tuple[float, ...],
) -> None:
    original = REGISTRY.lookup("unet_v1")
    assert isinstance(original, SequenceVersion)
    original = replace(
        original, background_datasets=datasets, background_weights=weights
    )
    twin, = sensor_checked_twins([original], DATASETS)
    assert twin.background_weights == expected


def test_twins_preserve_original_prefixes() -> None:
    original = REGISTRY.lookup("unet_v16")
    assert original.name == "unet_v16_hbo-hbr-dense"
    assert REGISTRY.lookup("unet_v16_hbo-hbr-den") is original
    assert REGISTRY.lookup(original.name) is original
    twin = REGISTRY.lookup(f"{original.name}-sc")
    assert REGISTRY.lookup(f"{original.name}-s") is twin


def test_list_shows_twins(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "list"])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert {line.split(" | ", 1)[0] for line in lines} == {
        version.name for version in REGISTRY.versions()
    }
    assert any(
        line.startswith("unet_v17_hbo-hbr-dense-gated-sc | ")
        and "checkpoint: unet_v16_hbo-hbr-dense-sc | " in line
        for line in lines
    )


def test_list_twins_prints_only_trainable_names_in_training_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "list", "--twins"])
    cli.main()
    captured = capsys.readouterr()
    names = captured.out.splitlines()
    steps_by_name = {
        version.name: version.training.num_steps
        for version in REGISTRY.versions()
        if isinstance(version, SequenceVersion)
        and version.name.endswith("-sc")
        and version.training is not None
    }
    assert captured.err == ""
    assert len(names) == len(steps_by_name)
    assert set(names) == steps_by_name.keys()
    steps = [steps_by_name[name] for name in names]
    assert steps == sorted(steps, reverse=True)


@pytest.mark.parametrize(("name", "workers", "error"), [
    ("lstm_v1", "1", "step_seeded_batches"),
    ("unet_v1", "1", "step_seeded_batches"),
    ("unet_v1", "0", "step_seeded_batches"),
    ("mcunet_v7", "1", "step_seeded_batches"),
    ("mcunet_v6", "-1", "nonnegative"),
])
def test_train_cli_rejects_unsupported_workers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    name: str, workers: str, error: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", "train", name, "--workers", workers])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_train_cli_passes_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[int] = []

    def train(version: SequenceVersion, *, workers: int) -> None:
        assert version is REGISTRY.lookup("mcunet_v6")
        received.append(workers)

    monkeypatch.setattr(
        sys, "argv", ["main.py", "train", "mcunet_v6", "--workers", "3"]
    )
    monkeypatch.setattr(train_denoiser, "main", train)
    cli.main()
    assert received == [3]
