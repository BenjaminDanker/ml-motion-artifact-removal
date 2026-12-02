import json
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import main as cli
from benchmark import simulated
from benchmark.motion import movement_masks
from benchmark.motion_metrics import motion_indicators, summarize_motion
from benchmark.settings import BenchmarkConfig
from config import PathsConfig
from pipelines import compare_evaluations


def test_motion_indicators_reward_removing_injected_jumps() -> None:
    time = np.arange(640) / 8
    clean = np.stack((np.sin(2 * np.pi * time), np.cos(2 * np.pi * time)))
    jumps = 10 * ((time >= 20).astype(float) - (time >= 50))
    reference = clean + jumps
    movement, quiet = movement_masks(time, np.array([20, 50]), (-1, 6), 3)
    assert movement[19 * 8] and movement[26 * 8]
    assert not quiet[16 * 8] and not quiet[29 * 8]
    assert quiet[16 * 8 - 1] and quiet[29 * 8 + 1]

    identity = summarize_motion(motion_indicators(reference, reference, movement, quiet))
    corrected = summarize_motion(motion_indicators(clean, reference, movement, quiet))
    assert identity["clean_stretches_kept_r"] == pytest.approx(1)
    assert corrected["clean_stretches_kept_r"] == pytest.approx(1)
    assert corrected["motion_left_in"] == pytest.approx(1, abs=0.01)
    assert corrected["motion_left_in"] < identity["motion_left_in"]


def test_simulated_cache_rebuilds_when_settings_or_recordings_change(
    tmp_path: Path, write_run: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = PathsConfig(raw_data_dir=tmp_path / "raw", processed_root=tmp_path)
    config = BenchmarkConfig(paths=paths, subjects=(17, 18), sampling_rate_hz=8)
    first = write_run(paths.raw_data_dir / "sub-17/nirs/task-Rest_nirs.snirf")
    write_run(paths.raw_data_dir / "sub-18/nirs/task-Rest_nirs.snirf")
    data, cache = simulated.load_simulated_benchmark(config)

    assert cache.parent == tmp_path / "benchmark_v1"
    assert data.subject_numbers.tolist() == [17, 17, 18, 18]
    assert data.clean_signals.shape == (4, 223)
    original = simulated._build
    calls = []

    def count_build(settings: BenchmarkConfig) -> simulated.SimulatedBenchmark:
        calls.append(settings)
        return original(settings)

    monkeypatch.setattr(simulated, "_build", count_build)
    cached, same_path = simulated.load_simulated_benchmark(config)
    assert same_path == cache and not calls
    np.testing.assert_array_equal(cached.noisy_signals, data.noisy_signals)

    changed = replace(config, random_seed=456)
    _, settings_cache = simulated.load_simulated_benchmark(changed)
    stat = first.stat()
    os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    _, inputs_cache = simulated.load_simulated_benchmark(config)
    assert calls == [changed, config]
    assert len({cache, settings_cache, inputs_cache}) == 3
    assert all(path.is_file() for path in (cache, settings_cache, inputs_cache))


@pytest.mark.parametrize(
    "other_benchmark, match", [
        ("benchmark_v2", "different benchmarks"),
        ("benchmark_v1", "different benchmark inputs"),
    ]
)
def test_compare_rejects_mismatched_benchmarks_or_inputs(
    tmp_path: Path, other_benchmark: str, match: str
) -> None:
    for index, name in enumerate(("benchmark_v1", other_benchmark)):
        path = tmp_path / f"version-{index}" / "evaluation.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"benchmark": name, "benchmark_inputs": index}))

    with pytest.raises(ValueError, match=match):
        compare_evaluations.main(results_root=tmp_path, benchmark="benchmark_v1")
    assert not list(tmp_path.glob("comparison*.md"))


@pytest.mark.parametrize("args, expected, benchmark", [
    ([], [], "benchmark_v3"),
    (
        ["tddr_v1", "--benchmark", "benchmark_v1", "none_v1"],
        ["tddr_v1_cedalion", "none_v1_uncorrected"], "benchmark_v1",
    ),
])
def test_compare_cli_resolves_optional_version_prefixes(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: list[str], benchmark: str
) -> None:
    calls = []

    def compare(names: list[str], *, benchmark: str) -> None:
        calls.append((names, benchmark))

    monkeypatch.setattr(compare_evaluations, "main", compare)
    monkeypatch.setattr(sys, "argv", ["main.py", "compare", *args])

    cli.main()

    assert calls == [(expected, benchmark)]
