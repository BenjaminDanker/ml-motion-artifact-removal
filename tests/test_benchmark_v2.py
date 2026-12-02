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
from benchmark.settings import BENCHMARK_V1, BENCHMARK_V2, BenchmarkConfig
from datasets import ds005929, ds006377, ds007420
from datasets.bids import events_path
from methods.base import Version
from pipelines import compare_evaluations, evaluate_denoiser
from training.splits import split_ds006377


def test_benchmark_v2_builds_caches_and_reports_both_parts(
    version_at: Callable[[str], Version], write_run: Callable[..., Path],
) -> None:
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

    compare_evaluations.main(results_root=paths.results_root)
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


@pytest.mark.parametrize(("options", "expected"), [
    ([], "benchmark_v2"), (["--benchmark", "benchmark_v1"], "benchmark_v1"),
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
