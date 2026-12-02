from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from config import CLASSICAL_DENOISING, PathsConfig, PreprocessingConfig
from datasets.bids import events_path
from preprocessing import hbo_conversion
from simulation.artifact_bank import ArtifactBank, ArtifactSegment, extract_segments
from training.artifact_cache import load_artifact_bank


def test_extract_subtracts_baseline_and_checks_window_and_power() -> None:
    time = np.arange(101)
    hbo = np.column_stack([3 + 0.1 * time, 30 + 0.1 * time])
    hbo[12:23, 0] += [1, 4, -2, 4, -2, 1, 5, 1, 2, 3, 4]
    hbo[23:, 0] += 4
    # Strong changes in a window leaving either edge and one overlapping its next.
    hbo[[2, 4, 6, 28, 30, 32, 97, 99], 1] += 6
    onsets = np.array([35, 2, 29, 59, 98, 13])
    labels = np.array(["S1D1", "S2D1"])
    segments = extract_segments(time, hbo, onsets, labels, 170, 1, power_factor=4)

    (segment,) = segments
    assert (segment.subject, segment.event_index, segment.channel) == (170, 5, "S1D1")
    assert segment.window_samples == 8
    np.testing.assert_array_equal(
        segment.samples, hbo[12:23, 0] - np.median(hbo[10:12, 0])
    )
    assert segment.samples[-1] > 4
    assert not extract_segments(time, hbo, onsets, labels, 170, 1, power_factor=1e6)
    # A next window inside the 3 s tail, or a last window inside the baseline.
    for neighbour in (23, 4):
        assert not extract_segments(
            time, hbo, np.array([13, neighbour]), labels, 170, 1, power_factor=4
        )


def test_bank_sampling_balances_subjects_before_segments() -> None:
    bank = ArtifactBank(tuple(
        ArtifactSegment(np.ones(3), 2, subject, 1, event, "S1D1")
        for subject, events in [(170, 1), (174, 10)]
        for event in range(events)
    ), {170: 1, 174: 10}, 8)
    rng = np.random.default_rng(5)
    drawn = [bank.sample(rng) for _ in range(6000)]
    fraction = sum(s.subject == 170 for s in drawn) / len(drawn)
    assert fraction == pytest.approx(0.5, abs=0.02)
    counts = np.bincount([s.event_index for s in drawn if s.subject == 174])
    np.testing.assert_allclose(counts / counts.sum(), 0.1, atol=0.02)


@pytest.mark.parametrize("subject", [171, 182])
def test_bank_refuses_test_subjects(tmp_path: Path, subject: int) -> None:
    paths = PathsConfig(raw_data_dir=tmp_path)
    with pytest.raises(ValueError, match=f"benchmark test subjects .*{subject}"):
        load_artifact_bank(paths, [170, subject], CLASSICAL_DENOISING.preprocessing, 4)


def test_bank_cache_tracks_settings_and_source_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = PathsConfig(
        raw_data_dir=tmp_path / "raw", processed_root=tmp_path / "cache"
    )
    recording = paths.raw_data_dir / "sub-170/nirs/task-Motion_nirs.snirf"
    recording.parent.mkdir(parents=True)
    recording.touch()
    sidecar = events_path(recording)
    sidecar.write_text("onset\n12\n56.5\n")
    calls = []

    def convert(
        path: Path, settings: PreprocessingConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append((path, settings))
        time = np.arange(256) / 4
        hbo = 3 + 0.1 * time + 4 * (time >= 12) - 3 * (time >= 57)
        return time, hbo[:, None], np.array(["S1D1"])

    monkeypatch.setattr(hbo_conversion, "convert_recording_to_hbo", convert)
    preprocessing = replace(
        CLASSICAL_DENOISING.preprocessing, target_sampling_rate_hz=2
    )
    bank, cache = load_artifact_bank(paths, [170], preprocessing, 4, prepare=True)
    saved, same = load_artifact_bank(paths, [170], preprocessing, 4)
    assert cache == same
    assert len(calls) == 1 and calls[0] == (recording, preprocessing)
    assert bank.summary() == saved.summary() == {
        "events": 2,
        "events_kept": 2,
        "segments_kept": 2,
        "per_subject": {170: {"events": 2, "events_kept": 2, "segments_kept": 2}},
    }
    assert [s.samples.size for s in saved.segments] == [21, 17]
    for first, second in zip(bank.segments, saved.segments, strict=True):
        np.testing.assert_array_equal(first.samples, second.samples)
        assert second.subject == 170 and second.channel == "S1D1"

    empty, selected = load_artifact_bank(paths, [170], preprocessing, 1e6, prepare=True)
    assert selected != cache and not empty.segments
    rate = replace(preprocessing, target_sampling_rate_hz=4)
    _, resampled = load_artifact_bank(paths, [170], rate, 4, prepare=True)
    assert resampled not in (cache, selected)

    sidecar.write_text("onset\n12\n")
    updated, edited = load_artifact_bank(paths, [170], preprocessing, 4, prepare=True)
    assert edited not in (cache, selected, resampled)
    assert updated.summary()["events"] == 1 and len(calls) == 4
