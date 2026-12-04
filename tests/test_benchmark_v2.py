import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from shutil import copyfile, copytree

import h5py
import numpy as np
import pytest

import main as cli
from benchmark import simulated
from benchmark.detection import detection_scores
from benchmark.inputs import input_id
from benchmark.motion import (
    ChromophoreMotionRecording, MotionRun, SensorCheckedMotionRecording,
    find_motion_runs, load_motion_recording,
)
from benchmark.motion_metrics import motion_indicators, summarize_motion
from benchmark.natural_motion import find_natural_motion_runs
from benchmark.semi_simulated import (
    ResponseDesign, detection_designs, response_designs, response_fit, response_glm,
)
from benchmark.settings import (
    BENCHMARK_V1,
    BENCHMARK_V2,
    BENCHMARK_V3,
    BENCHMARK_V4,
    BENCHMARK_V5,
    BENCHMARK_V6,
    BENCHMARK_V7,
    BENCHMARKS,
    BenchmarkConfig,
    BenchmarkV5Config,
    BenchmarkV6Config,
)
from config import PreprocessingConfig
from datasets import ds005929, ds006377, ds007420, rest_movie_working_memory
from datasets.bids import events_path
from methods.base import Denoiser, Version
from pipelines import compare_evaluations, evaluate_denoiser
from simulation.run import BROAD_MOTION
from training.splits import split_ds006377


@pytest.fixture
def benchmark_inputs(
    version_at: Callable[[str], Version], write_run: Callable[..., Path],
) -> tuple[Version, int, Path]:
    version = version_at("none_v1")
    paths = version.preparation.paths
    rest_root = paths.dataset_root(ds006377.NAME)
    for subject in (2, 5, 10):
        candidate = rest_root / f"sub-{subject}/nirs"
        candidate.mkdir(parents=True)
        (candidate / f"sub-{subject}_task-001RestingLH_run-1_nirs.snirf").touch()

    # Overlapping subject numbers exercise dataset-local grouping in the reports.
    subject = int(split_ds006377(rest_root).test_subjects[0])
    rest_folder = rest_root / f"sub-{subject}/nirs"
    rest = write_run(
        next(rest_folder.glob("*.snirf")), sampling_rate=10, has_stim=False,
    )
    events_path(rest).write_text("onset\n3\n25\n")
    original = paths.raw_data_dir / f"sub-{subject}/nirs"
    write_run(original / "task-Rest_nirs.snirf")
    motion = write_run(original / "task-Motion_nirs.snirf", has_stim=False)
    events_path(motion).write_text("onset\n12\n")

    motion_folder = paths.dataset_root(ds005929.NAME) / f"sub-{subject}/ses-1/nirs"
    new_motion = write_run(
        motion_folder / "task-MA_run-01_nirs.snirf",
        has_stim=False,
        sampling_rate=50,
    )
    with h5py.File(new_motion, "r+") as file:
        for key, values in file["nirs/probe"].items():
            if "Pos" in key:
                values[...] = values[...] / 10
    events_path(new_motion).write_text("onset\tduration\ttrial_type\n12\t10\tNod\n")
    return version, subject, rest


def test_benchmark_v2_builds_caches_and_reports_both_parts(
    benchmark_inputs: tuple[Version, int, Path],
) -> None:
    version, subject, rest = benchmark_inputs
    paths = version.preparation.paths
    benchmark = replace(
        BENCHMARK_V2, paths=paths, subjects=(subject,), sampling_rate_hz=8
    )
    groups, cache = simulated.load_simulated_benchmark(benchmark)
    assert isinstance(groups, list)
    np.testing.assert_array_equal(groups[0][1].time, np.arange(223) / 8)
    assert {name: data.noisy_signals.shape for name, data in groups} == {
        ds007420.NAME: (2, 223), ds006377.NAME: (2, 175),
    }
    cached, same_path = simulated.load_simulated_benchmark(benchmark)
    assert isinstance(cached, list)
    assert same_path == cache and cache.parent.name == benchmark.name
    for (_, data), (_, saved) in zip(groups, cached, strict=True):
        np.testing.assert_array_equal(data.noisy_signals, saved.noisy_signals)

    evaluate_denoiser.main(version, benchmark)
    new_report = version.results_dir / "evaluation_benchmark_v2.json"
    report = json.loads(new_report.read_text())
    assert report["benchmark_inputs"]["simulated"] == cache.stem
    for part, datasets in (
        ("simulated", {ds006377.NAME, ds007420.NAME}),
        ("real_motion", {ds005929.NAME, ds007420.NAME}),
    ):
        metrics = report["metrics"][part]
        assert set(metrics["per_dataset"]) == set(metrics["per_subject"]) == datasets
        for name in datasets:
            subject_scores = metrics["per_subject"][name][str(subject)]
            assert metrics["per_dataset"][name] == subject_scores
        assert metrics["uncorrected"] == metrics["output"]

    residuals = [
        (data.noisy_signals - data.clean_signals)[:, benchmark.skip_leading_samples:]
        for _, data in groups
    ]
    squared = np.concatenate([
        ((residual - residual.mean(axis=1, keepdims=True)) ** 2).ravel()
        for residual in residuals
    ])
    assert report["metrics"]["simulated"]["output"]["offset_free_rmse_m_mm"] == (
        pytest.approx(np.sqrt(squared.mean()))
    )
    for name in ("example_denoising", "example_real_motion"):
        assert (version.results_dir / f"{name}_benchmark_v2.png").is_file()
    with np.load(version.processed_dir / "denoised_benchmark_v2.npz") as output:
        for index, (_, data) in enumerate(groups):
            np.testing.assert_array_equal(
                output[f"run_{index}_denoised_signals"], data.noisy_signals
            )

    compare_evaluations.main(results_root=paths.results_root, benchmark=benchmark.name)
    table = (paths.results_root / "comparison_benchmark_v2.md").read_text()
    for heading in (
        "Simulated · ds006377", "Simulated · ds007420",
        "Real motion · ds005929", "Real motion · ds007420",
    ):
        assert heading in table
    assert "higher is better" in table and "closest to 1 is best" in table

    legacy = replace(BENCHMARK_V1, paths=paths, subjects=(subject,), sampling_rate_hz=8)
    evaluate_denoiser.main(version, legacy)
    (version.results_dir / "evaluation_benchmark_v1.json").rename(
        version.results_dir / "evaluation.json"
    )
    compare_evaluations.main(results_root=paths.results_root, benchmark=legacy.name)
    assert (paths.results_root / "comparison_benchmark_v1.md").read_text().startswith(
        "# Comparison on benchmark_v1\n"
    )
    assert new_report.is_file()
    assert (paths.results_root / "comparison_benchmark_v2.md").is_file()

    events_path(rest).write_text("onset\n3\n24.5\n")
    changed, changed_path = simulated.load_simulated_benchmark(benchmark)
    assert isinstance(changed, list)
    assert changed_path != cache
    assert changed[1][1].time.size < groups[1][1].time.size


def test_benchmark_v3_caches_full_runs_and_scores_hbr(
    benchmark_inputs: tuple[Version, int, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    version, subject, rest = benchmark_inputs
    paths = version.preparation.paths
    config = replace(BENCHMARK_V3, paths=paths, subjects=(subject,), sampling_rate_hz=8)
    groups, cache = simulated.load_simulated_benchmark(config)
    assert isinstance(groups, list)
    assert cache.parent.name == "benchmark_v3"
    for (_, run), (channels, samples) in zip(groups, [(2, 223), (2, 175)], strict=True):
        assert isinstance(run, simulated.SimulatedRunBenchmark)
        assert run.noisy_signals.shape == run.noisy_hbr.shape == (channels, samples)
        np.testing.assert_array_equal(run.channel_labels, ["S1D1", "S2D1"])
        np.testing.assert_array_equal(run.subject_numbers, [subject, subject])
        assert np.any(run.hbr_hrf_amplitudes < 0)

    with monkeypatch.context() as patch:
        def unexpected_build(*args: object, **kwargs: object) -> None:
            pytest.fail("A warm v3 cache should skip preprocessing and simulation.")

        patch.setattr(simulated, "load_resting_state_runs", unexpected_build)
        restored, same_cache = simulated.load_simulated_benchmark(config)
    assert cache == same_cache
    assert isinstance(restored, list)
    for (dataset, expected), (saved_dataset, actual) in zip(
        groups, restored, strict=True
    ):
        assert dataset == saved_dataset
        for name, values in vars(expected).items():
            np.testing.assert_array_equal(getattr(actual, name), values)

    calls = []

    class RunDenoiser(Denoiser):
        def denoise(
            self, signals: np.ndarray, sampling_rate_hz: float,
            *, signal_seconds: list[float] | None = None,
        ) -> np.ndarray:
            pytest.fail("v3 should use the run-level API.")

        def denoise_run(
            self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
            sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            assert sampling_rate_hz == 8
            assert hbo.shape == hbr.shape and hbo.shape[0] == 2
            np.testing.assert_array_equal(channel_labels, ["S1D1", "S2D1"])
            assert not np.array_equal(hbo, hbr)
            calls.append(hbo.shape[1])
            return hbo, hbr

    monkeypatch.setattr(type(version), "load", lambda self, config: RunDenoiser())
    evaluate_denoiser.main(version, config)
    assert len(calls) == 4
    assert calls[:2] == [223, 175]
    report = json.loads((version.results_dir / "evaluation_benchmark_v3.json").read_text())
    metrics = report["metrics"]
    assert report["benchmark_inputs"]["simulated"] == cache.stem
    for part in ("simulated", "simulated_hbr", "real_motion"):
        assert metrics[part]["output"] == metrics[part]["uncorrected"]
        assert len(metrics[part]["per_dataset"]) == 2
        assert len(metrics[part]["per_subject"]) == 2
    assert metrics["simulated_hbr"]["output"]["hrf_amplitude_rmse_m_mm"] is not None
    with np.load(version.processed_dir / "denoised_benchmark_v3.npz") as output:
        np.testing.assert_array_equal(output["run_0_denoised_hbr"], groups[0][1].noisy_hbr)
    with np.load(version.processed_dir / "denoised_motion_benchmark_v3.npz") as output:
        np.testing.assert_array_equal(
            output["run_0_preprocessed_hbr"], output["run_0_denoised_hbr"]
        )
    compare_evaluations.main(results_root=paths.results_root)
    table = (paths.results_root / "comparison_benchmark_v3.md").read_text()
    assert "HbR" not in table

    events_path(rest).write_text("onset\n3\n24.5\n")
    _, changed_cache = simulated.load_simulated_benchmark(config)
    assert changed_cache != cache


@pytest.mark.parametrize("name", ["cbsi_v1", "pca_v1"])
def test_two_chromophore_baselines_evaluate_on_shared_v3_inputs(
    benchmark_inputs: tuple[Version, int, Path],
    version_at: Callable[[str], Version],
    name: str,
) -> None:
    version = version_at(name)
    _, subject, _ = benchmark_inputs
    config = replace(
        BENCHMARK_V3, paths=version.preparation.paths, subjects=(subject,),
        sampling_rate_hz=8,
    )
    _, cache = simulated.load_simulated_benchmark(config)
    evaluate_denoiser.main(version, config)
    report = json.loads((version.results_dir / "evaluation_benchmark_v3.json").read_text())
    assert report["benchmark_inputs"]["simulated"] == cache.stem
    assert "simulated_hbr" in report["metrics"]


def test_benchmark_v4_draws_shared_block_designs_by_run() -> None:
    assert tuple(BENCHMARKS) == tuple(f"benchmark_v{i}" for i in range(1, 8))
    assert BENCHMARK_V4.simulation is BROAD_MOTION
    config = replace(BENCHMARK_V4, sampling_rate_hz=8)
    run = MotionRun(171, 1, Path("motion.snirf"), Path("motion_events.tsv"))
    designs = list(response_designs(run, (4, 1600), config))
    assert len(designs) == len({tuple(design.onsets_sec) for design in designs}) == 3
    for design in designs:
        spacing = np.diff(design.onsets_sec)
        assert (30 <= spacing).all() and (spacing <= 50).all()
        assert design.onsets_sec[-1] + 20 <= 200
        np.testing.assert_array_equal(design.regressors[1, 4:], design.regressors[0, :-4])
        np.testing.assert_array_equal(design.amplitudes[1], -0.3 * design.amplitudes[0])
        assert (design.amplitudes[0] >= 7.5e-5).all()
        assert (design.amplitudes[0] <= 1.5e-4).all()
    fewer_channels = list(response_designs(run, (2, 1600), config))
    for first, second in zip(designs, fewer_channels, strict=True):
        np.testing.assert_array_equal(first.onsets_sec, second.onsets_sec)
        np.testing.assert_array_equal(first.regressors, second.regressors)
        np.testing.assert_array_equal(first.amplitudes[:, :2], second.amplitudes)


def test_benchmark_v4_scores_and_saves_injections_for_each_method(
    benchmark_inputs: tuple[Version, int, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity, subject, _ = benchmark_inputs
    zeros = replace(identity, name="none_v2_zeros")
    paths = identity.preparation.paths
    config = replace(BENCHMARK_V4, paths=paths, subjects=(subject,), sampling_rate_hz=8)
    original_loader = evaluate_denoiser.load_motion_recording

    def motion_free(
        run: MotionRun, benchmark: BenchmarkConfig, preprocessing: PreprocessingConfig,
    ) -> ChromophoreMotionRecording:
        recording = original_loader(run, benchmark, preprocessing)
        assert isinstance(recording, ChromophoreMotionRecording)
        hbo = np.broadcast_to(1e-5 + 1e-6 * recording.time, recording.reference.shape)
        hbr = -hbo / 4
        return replace(
            recording, reference=hbo, preprocessed=hbo,
            reference_hbr=hbr, preprocessed_hbr=hbr,
        )

    class DenoiserSpy(Denoiser):
        def __init__(self, zero: bool) -> None:
            self.zero = zero
            self.calls = 0

        def denoise(
            self, signals: np.ndarray, sampling_rate_hz: float,
            *, signal_seconds: list[float] | None = None,
        ) -> np.ndarray:
            pytest.fail("v4 should use the run-level API.")

        def denoise_run(
            self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
            sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.calls += 1
            if self.zero:
                return np.zeros_like(hbo), np.zeros_like(hbr)
            return hbo, hbr

    methods = {version.name: DenoiserSpy(version == zeros) for version in (identity, zeros)}
    monkeypatch.setattr(evaluate_denoiser, "load_motion_recording", motion_free)
    monkeypatch.setattr(type(identity), "load", lambda self, config: methods[self.name])
    for version in (identity, zeros):
        evaluate_denoiser.main(version, config)
        assert methods[version.name].calls == 2 + 2 * (1 + 3)
        report = json.loads((version.results_dir / "evaluation_benchmark_v4.json").read_text())
        scores = report["metrics"]["semi_simulated"]
        assert set(scores["per_dataset"]) == {ds007420.NAME, ds005929.NAME}
        expected = pytest.approx(100, abs=5) if version == zeros else pytest.approx(0, abs=1e-10)
        for group in (scores, *scores["per_dataset"].values()):
            for key, value in group["output"].items():
                assert group["uncorrected"][key] == pytest.approx(0, abs=1e-10)
                assert value == expected

    file_name = "denoised_motion_benchmark_v4.npz"
    with (
        np.load(identity.processed_dir / file_name) as a,
        np.load(zeros.processed_dir / file_name) as b,
    ):
        for run in range(2):
            for design in range(3):
                prefix = f"run_{run}_injection_{design}"
                for key in ("onsets_sec", "regressors", "amplitudes"):
                    np.testing.assert_array_equal(a[f"{prefix}_{key}"], b[f"{prefix}_{key}"])
                for index, suffix in enumerate(("", "_hbr")):
                    added = a[f"{prefix}_amplitudes"][index, :, None] * (
                        a[f"{prefix}_regressors"][index]
                    )
                    np.testing.assert_array_equal(
                        a[f"{prefix}_denoised{suffix}"],
                        a[f"run_{run}_preprocessed{suffix}"] + added,
                    )
    compare_evaluations.main(results_root=paths.results_root, benchmark=config.name)
    table = (paths.results_root / "comparison_benchmark_v4.md").read_text()
    assert "HbO brain response added" in table and "HbR brain response added" in table
    assert "Semi-simulated real motion · ds005929" in table
    assert "Semi-simulated real motion · ds007420" in table


@pytest.mark.parametrize("inject", [True, False])
def test_benchmark_v5_detects_injected_responses(
    benchmark_inputs: tuple[Version, int, Path], monkeypatch: pytest.MonkeyPatch,
    inject: bool,
) -> None:
    version, subject, _ = benchmark_inputs
    paths = version.preparation.paths
    config = replace(BENCHMARK_V5, paths=paths, subjects=(subject,), sampling_rate_hz=8)
    original_loader = evaluate_denoiser.load_motion_recording

    def weak_background(
        run: MotionRun, benchmark: BenchmarkConfig, preprocessing: PreprocessingConfig,
    ) -> ChromophoreMotionRecording:
        recording = original_loader(run, benchmark, preprocessing)
        assert isinstance(recording, ChromophoreMotionRecording)
        rng = np.random.default_rng(int(run.dataset[2:]))
        hbo, hbr = rng.normal(0, 1e-6, size=(2, *recording.reference.shape))
        return replace(
            recording, reference=hbo, preprocessed=hbo,
            reference_hbr=hbr, preprocessed_hbr=hbr,
        )

    calls = []

    class Identity(Denoiser):
        def denoise(
            self, signals: np.ndarray, sampling_rate_hz: float,
            *, signal_seconds: list[float] | None = None,
        ) -> np.ndarray:
            pytest.fail("v5 should use the run-level API.")

        def denoise_run(
            self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
            sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            calls.append(hbo.shape)
            return hbo, hbr if inject else None

    monkeypatch.setattr(evaluate_denoiser, "load_motion_recording", weak_background)
    monkeypatch.setattr(type(version), "load", lambda self, config: Identity())
    if inject:
        v4 = replace(BENCHMARK_V4, paths=paths, subjects=(subject,), sampling_rate_hz=8)
        evaluate_denoiser.main(version, v4)
        v4_file = version.results_dir / "evaluation_benchmark_v4.json"
        v4_metrics = json.loads(v4_file.read_text())["metrics"]
        v4_calls = calls.copy()
        calls.clear()
    else:
        draw_designs = evaluate_denoiser.detection_designs

        def zero_amplitudes(
            run: MotionRun, shape: tuple[int, int], benchmark: BenchmarkV5Config,
        ) -> Iterator[ResponseDesign]:
            for design in draw_designs(run, shape, benchmark):
                yield replace(design, amplitudes=np.zeros_like(design.amplitudes))

        monkeypatch.setattr(evaluate_denoiser, "detection_designs", zero_amplitudes)

    evaluate_denoiser.main(version, config)
    assert len(calls) == 2 + 2 * (1 + 3 + 3)
    report_file = version.results_dir / "evaluation_benchmark_v5.json"
    metrics = json.loads(report_file.read_text())["metrics"]
    scores = metrics.pop("detection")
    if inject:
        assert calls[:len(v4_calls)] == v4_calls
        assert metrics == v4_metrics
    assert set(scores["per_dataset"]) == {ds007420.NAME, ds005929.NAME}
    expected = 1 if inject else 0.5
    path = version.processed_dir / "denoised_motion_benchmark_v5.npz"
    with np.load(path) as output:
        for chromophore in ("hbo", "hbr"):
            for dataset, group in [(None, scores), *scores["per_dataset"].items()]:
                for label in ("uncorrected", "output"):
                    if label == "output" and chromophore == "hbr" and not inject:
                        assert group[label]["hbr_auc"] is None
                        assert group[label]["hbr_tpr_at_5pct_fpr"] is None
                        missing = "run_0_detection_0_output_hbr_positive_t_statistics"
                        assert missing not in output
                        continue
                    assert group[label][f"{chromophore}_auc"] == expected
                    samples = [
                        np.concatenate([
                            output[f"run_{index}_detection_{design}_{label}_"
                                   f"{chromophore}_{kind}_t_statistics"]
                            for index, name in enumerate(output["datasets"])
                            if dataset is None or dataset == name
                            for design in range(3)
                        ])
                        for kind in ("positive", "negative")
                    ]
                    for key, value in detection_scores(*samples).items():
                        assert group[label][f"{chromophore}_{key}"] == value

    compare_evaluations.main(results_root=paths.results_root, benchmark=config.name)
    table = (paths.results_root / "comparison_benchmark_v5.md").read_text()
    first_header = table.splitlines()[2]
    for dataset in scores["per_dataset"]:
        assert f"Response detection in real motion · {dataset}" in table
    assert first_header.index("HbR brain response added") < first_header.index(
        "HbO response detection"
    )
    for chromophore in ("HbO", "HbR"):
        auc_header = f"{chromophore} response detection in real motion, ROC AUC"
        assert auc_header in first_header
        assert f"{chromophore} responses detected at 5% false alarms" in first_header


@pytest.fixture
def natural_benchmark_inputs(
    benchmark_inputs: tuple[Version, int, Path],
    write_run: Callable[..., Path],
    add_gyro: Callable[..., None],
) -> tuple[Version, BenchmarkV6Config]:
    version, subject, _ = benchmark_inputs
    paths = version.preparation.paths
    config = replace(BENCHMARK_V6, paths=paths, subjects=(subject,), sampling_rate_hz=8)
    root = paths.dataset_root(rest_movie_working_memory.NAME)
    for subject in range(1, 17):
        (root / f"sub-{subject}/nirs").mkdir(parents=True)
    held_out = config.test_subjects(rest_movie_working_memory.NAME, root)
    for subject in held_out:
        for task, run in (("RS", 1), ("RS", 2), ("M2HO1", 1), ("M1CC1", 2)):
            path = write_run(
                root / f"sub-{subject}/nirs/sub-{subject}_task-{task}_run-{run}_nirs.snirf",
                bad_outside_rest=False,
            )
            add_gyro(path, *((12,) if task == "RS" else ()))
    return version, config


def test_v6_scores_natural_motion_without_changing_inherited_results(
    natural_benchmark_inputs: tuple[Version, BenchmarkV6Config],
) -> None:
    version, config = natural_benchmark_inputs
    paths = config.paths
    dataset = rest_movie_working_memory.NAME
    held_out = config.test_subjects(dataset, paths.dataset_root(dataset))
    sources = find_natural_motion_runs(config)
    assert len(sources) == 16
    assert {run.subject for run in sources} == set(held_out)
    assert next(run for run in sources if run.task == "movie").run == 1
    rest, movie = sources[0], sources[8]
    shape = (2, 350)
    recovery = next(response_designs(rest, shape, config))
    np.testing.assert_array_equal(
        recovery.onsets_sec, next(response_designs(rest, shape, config)).onsets_sec
    )
    assert not np.array_equal(
        recovery.onsets_sec, next(detection_designs(rest, shape, config)).onsets_sec
    )
    assert not np.array_equal(
        recovery.onsets_sec, next(response_designs(movie, shape, config)).onsets_sec
    )

    evaluate_denoiser.main(version, config.v5_config())
    evaluate_denoiser.main(version, config)
    v5, v6 = (
        json.loads((version.results_dir / f"evaluation_benchmark_v{number}.json").read_text())
        for number in (5, 6)
    )
    scores = v6["metrics"].pop("natural_motion")
    assert v6["metrics"] == v5["metrics"]
    fingerprint = v6["benchmark_inputs"].pop("natural_motion")
    assert v6["benchmark_inputs"] == v5["benchmark_inputs"]
    assert fingerprint == input_id(
        config, (run.recording_path for run in sources), rest_movie_working_memory.NAME
    )
    assert len(v6["dataset"]["natural_motion_runs"]) == 16
    assert set(scores["per_task"]) == {"rest", "movie"}
    assert scores["per_task"]["movie"]["output"]["motion_left_in"] is None
    assert scores["per_task"]["movie"]["output"]["clean_stretches_kept_r"] == pytest.approx(1)

    archive = version.processed_dir / "denoised_natural_motion_benchmark_v6.npz"
    with np.load(archive) as arrays:
        start = config.skip_leading_samples
        motion = []
        positive, negative = [], []
        for index, task in enumerate(arrays["tasks"]):
            prefix = f"run_{index}"
            time = arrays[f"{prefix}_time"]
            movement = arrays[f"{prefix}_imu_movement"]
            quiet = arrays[f"{prefix}_imu_quiet"]
            if task == "rest":
                absolute = time + 2.125
                np.testing.assert_array_equal(movement, (absolute >= 11) & (absolute <= 13))
                np.testing.assert_array_equal(quiet, (absolute < 8) | (absolute > 16))
                assert time.size == 223
            else:
                assert not movement.any() and quiet.all()
                assert time.size == 272
            motion.append(motion_indicators(
                arrays[f"{prefix}_denoised"][:, start:],
                arrays[f"{prefix}_reference"][:, start:], movement[start:], quiet[start:],
            ))
            for design in range(3):
                key = f"{prefix}_detection_{design}_output_hbo"
                positive.extend(arrays[f"{key}_positive_t_statistics"])
                negative.extend(arrays[f"{key}_negative_t_statistics"])
        for key, value in summarize_motion(np.concatenate(motion)).items():
            assert scores["output"][key] == value
        for key, value in detection_scores(np.array(positive), np.array(negative)).items():
            assert scores["output"][f"hbo_{key}"] == value
    assert scores["output"]["hbo_amplitude_error_percent"] == (
        scores["uncorrected"]["hbo_amplitude_error_percent"]
    )
    assert scores["output"]["hbr_amplitude_error_percent"] is None
    assert scores["output"]["hbr_auc"] is None
    assert scores["uncorrected"]["hbr_auc"] is not None

    compare_evaluations.main(results_root=paths.results_root, benchmark=config.name)
    table = (paths.results_root / "comparison_benchmark_v6.md").read_text()
    header = table.splitlines()[2]
    assert header.index("HbR response detection in real motion") < header.index(
        "Natural motion left in, IMU-marked"
    )
    for task in ("rest", "movie"):
        assert f"## Natural motion · {task}" in table
    for chromophore in ("HbO", "HbR"):
        assert f"{chromophore} response added to natural motion" in header
        assert f"{chromophore} response detection in natural motion, ROC AUC" in header


def test_v7_combines_motion_masks_and_labels_comparison_columns(
    natural_benchmark_inputs: tuple[Version, BenchmarkV6Config],
    add_gyro: Callable[..., None],
    tmp_path: Path,
) -> None:
    version, v6 = natural_benchmark_inputs
    config = replace(
        BENCHMARK_V7, paths=v6.paths, subjects=v6.subjects, sampling_rate_hz=8,
        min_clean_stretch_sec=15,
    )
    assert config.v6_config() == v6
    for dataset in (ds007420, ds006377):
        root = config.paths.dataset_root(dataset.NAME)
        for path in root.rglob("*Rest*_nirs.snirf"):
            if path.stat().st_size:
                add_gyro(path)
    run, added = find_motion_runs(config)
    add_gyro(run.recording_path, 13, 26)
    recording = load_motion_recording(run, config, version.denoising.preprocessing)
    assert isinstance(recording, SensorCheckedMotionRecording)
    time = recording.time
    event = (time >= 11) & (time <= 18)
    extra = (time >= 25) & (time <= 27)
    quiet = ((time < 8) | (time > 21)) & ((time < 22) | (time > 30))
    np.testing.assert_array_equal(recording.imu_extra_movement, extra)
    np.testing.assert_array_equal(recording.movement, event | extra)
    np.testing.assert_array_equal(recording.quiet, quiet)
    preprocessing = version.denoising.preprocessing
    legacy = load_motion_recording(added, v6.v5_config(), preprocessing)
    added_recording = load_motion_recording(added, config, preprocessing)
    assert type(added_recording) is type(legacy)
    for key, values in vars(legacy).items():
        np.testing.assert_array_equal(getattr(added_recording, key), values)
    start = config.skip_leading_samples
    for designs in (response_designs, detection_designs):
        design = next(designs(run, recording.reference.shape, config))
        unmasked = next(designs(run, recording.reference.shape, v6))
        np.testing.assert_array_equal(design.onsets_sec, unmasked.onsets_sec)
        rows, fit = response_fit(recording, design.regressors[0], start)
        keep = (event | extra | quiet)[start:]
        np.testing.assert_array_equal(rows, np.flatnonzero(keep) + start)
        expected_fit = response_glm(design.regressors[0, start:])[keep]
        np.testing.assert_array_equal(fit, expected_fit)

    evaluate_denoiser.main(version, v6)
    evaluate_denoiser.main(version, config)
    v6_report, v7_report = (
        json.loads((version.results_dir / f"evaluation_{item.name}.json").read_text())
        for item in (v6, config)
    )
    assert v7_report["metrics"]["natural_motion"] == (
        v6_report["metrics"]["natural_motion"]
    )
    for part in ("real_motion", "semi_simulated", "detection"):
        assert v7_report["metrics"][part]["per_dataset"][ds005929.NAME] == (
            v6_report["metrics"][part]["per_dataset"][ds005929.NAME]
        )
    sensor_checks = v7_report["dataset"]["sensor_checks"]
    assert set(sensor_checks["simulated"]) == {ds007420.NAME, ds006377.NAME}
    assert sensor_checks["real_motion"][ds007420.NAME]["extra_movement_seconds"] == (
        np.count_nonzero(extra) / 8
    )
    assert v7_report["dataset"]["motion_runs"][0]["imu_available"]

    copied_paths = replace(
        config.paths, raw_data_dir=tmp_path / "copied/raw",
        processed_root=tmp_path / "copied/processed",
    )
    for dataset in (
        ds007420.NAME, ds006377.NAME, ds005929.NAME, rest_movie_working_memory.NAME,
    ):
        copytree(
            config.paths.dataset_root(dataset), copied_paths.dataset_root(dataset),
            copy_function=copyfile,
        )
    copied_version = replace(
        version, name=f"{version.name}-copied",
        preparation=replace(version.preparation, paths=copied_paths),
    )
    evaluate_denoiser.main(copied_version, replace(config, paths=copied_paths))
    copied_report = json.loads(
        (copied_version.results_dir / "evaluation_benchmark_v7.json").read_text()
    )
    assert copied_report["benchmark_inputs"] == v7_report["benchmark_inputs"]
    assert copied_report["metrics"] == v7_report["metrics"]

    headers = []
    for item in (v6, config):
        compare_evaluations.main(
            results_root=config.paths.results_root, benchmark=item.name
        )
        table = (config.paths.results_root / f"comparison_{item.name}.md").read_text()
        headers.append(table.splitlines()[2])
    assert headers[1].replace(", sensor-checked", "") == headers[0]
    # Only the simulated columns: pooled real motion still includes ds005929.
    assert headers[1].count("sensor-checked") == 5
    assert "Natural motion left in, IMU-marked" in headers[1]
    for part in (
        "Real motion", "Semi-simulated real motion",
        "Response detection in real motion",
    ):
        heading = f"## {part} · ds005929\n\n"
        assert "sensor-checked" not in table.split(heading)[1].splitlines()[0]


@pytest.mark.parametrize(("options", "expected"), [
    ([], "benchmark_v3"),
    (["--benchmark", "benchmark_v1"], "benchmark_v1"),
    (["--benchmark", "benchmark_v2"], "benchmark_v2"),
    (["--benchmark", "benchmark_v3"], "benchmark_v3"),
    (["--benchmark", "benchmark_v4"], "benchmark_v4"),
    (["--benchmark", "benchmark_v5"], "benchmark_v5"),
    (["--benchmark", "benchmark_v6"], "benchmark_v6"),
    (["--benchmark", "benchmark_v7"], "benchmark_v7"),
])
def test_evaluate_cli_selects_benchmark(
    monkeypatch: pytest.MonkeyPatch, options: list[str], expected: str,
) -> None:
    calls = []

    def evaluate(version: Version, config: BenchmarkConfig) -> None:
        calls.append((version.name, config.name))

    monkeypatch.setattr(evaluate_denoiser, "main", evaluate)
    monkeypatch.setattr(sys, "argv", ["main.py", "evaluate", "none_v1", *options])
    cli.main()
    assert calls == [("none_v1_uncorrected", expected)]


@pytest.mark.parametrize("name", [None, *BENCHMARKS])
def test_compare_cli_selects_benchmark(
    monkeypatch: pytest.MonkeyPatch, name: str | None,
) -> None:
    calls = []

    def compare(versions: list[str], *, benchmark: str) -> None:
        calls.append((versions, benchmark))

    options = ["--benchmark", name] if name is not None else []
    monkeypatch.setattr(compare_evaluations, "main", compare)
    monkeypatch.setattr(sys, "argv", ["main.py", "compare", "none_v1", *options])
    cli.main()
    assert calls == [(["none_v1_uncorrected"], name or "benchmark_v3")]
