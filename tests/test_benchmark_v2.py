import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

import main as cli
from benchmark import simulated
from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2, BENCHMARK_V3, BenchmarkConfig
from datasets import ds005929, ds006377, ds007420
from datasets.bids import events_path
from methods.base import Denoiser, Version
from pipelines import compare_evaluations, evaluate_denoiser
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


@pytest.mark.parametrize(("options", "expected"), [
    ([], "benchmark_v3"),
    (["--benchmark", "benchmark_v1"], "benchmark_v1"),
    (["--benchmark", "benchmark_v2"], "benchmark_v2"),
    (["--benchmark", "benchmark_v3"], "benchmark_v3"),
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


@pytest.mark.parametrize("name", [None, "benchmark_v1", "benchmark_v2", "benchmark_v3"])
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
