"""Share ds007420 motion artifact banks between sequence versions."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config import PathsConfig, PreprocessingConfig
from datasets import ds007420
from datasets.bids import RunPath, events_path, file_manifest
from preprocessing.resampling import interpolate_hbo, uniform_time_grid
from simulation.artifact_bank import (
    BASELINE_SEC,
    QUIET_MARGIN_SEC,
    TAIL_SEC,
    ArtifactBank,
    ArtifactSegment,
    extract_segments,
)


def load_artifact_bank(
    paths: PathsConfig,
    subjects: Iterable[int],
    preprocessing: PreprocessingConfig,
    power_factor: float,
    *,
    prepare: bool = False,
    rebuild: bool = False,
) -> tuple[ArtifactBank, Path]:
    """Load a matching ds007420 bank or build it during preparation."""
    subjects = sorted(set(map(int, subjects)))
    if overlap := sorted(set(subjects).intersection(ds007420.TEST_SUBJECTS)):
        raise ValueError(
            f"ds007420 benchmark test subjects {overlap} cannot supply artifacts."
        )
    if not subjects:
        raise ValueError("The artifact bank needs at least one ds007420 subject.")
    rate = preprocessing.target_sampling_rate_hz
    if rate is None or not np.isfinite(rate) or rate <= 0:
        raise ValueError("The artifact bank needs a finite, positive sampling rate.")

    root = paths.dataset_root(ds007420.NAME).resolve()
    runs = ds007420.motion_runs(root, subjects)
    if missing := sorted(set(subjects) - {subject for subject, _, _ in runs}):
        raise FileNotFoundError(
            f"Missing ds007420 motion recordings for subjects {missing}."
        )
    files = [file for _, _, path in runs for file in (path, events_path(path))]
    settings = {
        "root": str(root),
        "recordings": file_manifest(root, files),
        "preprocessing": asdict(preprocessing),
        "subjects": subjects,
        "selection": {
            "power_factor": power_factor,
            "window_sec": ds007420.MOTION_WINDOW_SEC,
            "baseline_sec": BASELINE_SEC,
            "quiet_margin_sec": QUIET_MARGIN_SEC,
            "tail_sec": TAIL_SEC,
        },
        "schema": 2,
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    cache = paths.processed_root / "artifact_banks" / f"{ds007420.NAME}-{key}.npz"
    if cache.is_file() and not (prepare and rebuild):
        bank = _read_bank(cache)
    elif prepare:
        bank = _build_bank(runs, preprocessing, rate, power_factor)
        _save_bank(cache, bank)
    else:
        raise FileNotFoundError(f"Missing artifact bank at {cache}. Run prepare again.")
    if set(bank.event_counts) != set(subjects) or set(bank.subjects) - set(subjects):
        raise ValueError(f"Subjects in artifact bank {cache} do not match the split.")
    if bank.sampling_rate_hz != rate:
        raise ValueError(f"The sampling rate in artifact bank {cache} does not match.")
    return bank, cache


def _build_bank(
    runs: list[RunPath],
    preprocessing: PreprocessingConfig,
    rate: float,
    power_factor: float,
) -> ArtifactBank:
    from preprocessing.hbo_conversion import (
        RecordingTooShortError,
        convert_recording_to_hbo,
    )

    events: dict[int, int] = {}
    segments = []
    for subject, run, path in runs:
        onsets = ds007420.motion_onsets(events_path(path))
        events[subject] = events.get(subject, 0) + onsets.size
        try:
            converted = convert_recording_to_hbo(path, preprocessing)
        except RecordingTooShortError:
            continue
        if converted is None:
            continue
        source_time, hbo, labels = converted
        time = uniform_time_grid(source_time[-1], rate)
        segments.extend(extract_segments(
            time, interpolate_hbo(source_time, hbo, time), onsets, labels,
            subject, run, power_factor=power_factor,
        ))
    return ArtifactBank(tuple(segments), events, rate)


def _save_bank(path: Path, bank: ArtifactBank) -> None:
    samples = [segment.samples for segment in bank.segments]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        np.savez(
            temporary_path,
            sampling_rate_hz=bank.sampling_rate_hz,
            samples=np.concatenate(samples) if samples else np.empty(0),
            offsets=np.r_[0, np.cumsum([row.size for row in samples], dtype=int)],
            window_samples=[segment.window_samples for segment in bank.segments],
            subjects=[segment.subject for segment in bank.segments],
            runs=[segment.run for segment in bank.segments],
            event_indices=[segment.event_index for segment in bank.segments],
            channels=[segment.channel for segment in bank.segments],
            event_counts=np.array(list(bank.event_counts.items()), dtype=int),
        )
        temporary_path.replace(path)


def _read_bank(path: Path) -> ArtifactBank:
    with np.load(path) as arrays:
        samples, offsets = arrays["samples"], arrays["offsets"]
        segments = tuple(
            ArtifactSegment(
                samples[start:stop], int(window), int(subject), int(run),
                int(event), str(channel),
            )
            for start, stop, window, subject, run, event, channel in zip(
                offsets[:-1], offsets[1:], arrays["window_samples"],
                arrays["subjects"], arrays["runs"], arrays["event_indices"],
                arrays["channels"], strict=True,
            )
        )
        events = {int(subject): int(count) for subject, count in arrays["event_counts"]}
        rate = float(arrays["sampling_rate_hz"].item())
    return ArtifactBank(segments, events, rate)
