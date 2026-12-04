"""Extract contiguous motion-free background stretches for training."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from cedalion import io

from datasets import ds006377, ds007420, rest_movie_working_memory
from datasets.bids import RunPath
from datasets.imu import recording_motion, within_seconds
from preprocessing.dataset_loading import RestingRun

QUIET_MARGIN_SEC = 3


def _quiet_samples(path: Path, dataset: str, time: np.ndarray) -> np.ndarray | None:
    if dataset == ds006377.NAME:
        recording = ds006377.read_recording(path)
        block = ds006377.rest_block(path)
    elif dataset == rest_movie_working_memory.NAME:
        recording = rest_movie_working_memory.read_recording(path)
        block = rest_movie_working_memory.rest_block(recording)
    else:
        recording = io.read_snirf(path)[0]
        block = ds007420.rest_block(recording)

    native, motion = recording_motion(recording)
    if motion is None:
        return None
    origin = native[0]
    if block is not None:
        start = block[0]
        if dataset == ds006377.NAME:
            first = np.searchsorted(native - origin, start, side="right")
        else:
            raw_time = recording["amp"].time.to_numpy()
            first = np.searchsorted(raw_time, start, side="right")
        origin = native[first]
    return ~within_seconds(time + origin, native[motion], QUIET_MARGIN_SEC)


def quiet_stretches(quiet: np.ndarray, crop_length: int) -> list[slice]:
    """Keep uninterrupted quiet intervals that can hold a full crop."""
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    return [
        slice(start, stop) for start, stop in edges.reshape(-1, 2)
        if stop - start >= crop_length
    ]


def clean_background(
    runs: Sequence[RestingRun], paths: Sequence[RunPath], dataset: str,
    crop_length: int, rate: float,
) -> tuple[list[RestingRun], float]:
    """Crop out movement and give each surviving stretch its own run number."""
    recordings = {(subject, run): path for subject, run, path in paths}
    last_run: dict[int, int] = {}
    for subject, run, _ in paths:
        last_run[subject] = max(last_run.get(subject, 0), run)
    cleaned = []
    removed = 0
    for run in runs:
        subject = run.subject_number
        path = recordings[subject, run.run_number]
        quiet = _quiet_samples(path, dataset, run.time)
        if quiet is None:
            cleaned.append(run)
            continue
        stretches = quiet_stretches(quiet, crop_length)
        removed += run.time.size - sum(part.stop - part.start for part in stretches)
        for index, part in enumerate(stretches):
            number = run.run_number
            if index:
                last_run[subject] += 1
                number = last_run[subject]
            cleaned.append(replace(
                run, run_number=number, time=run.time[part] - run.time[part.start],
                hbo=run.hbo[part], hbr=run.hbr[part] if run.hbr is not None else None,
            ))
    return cleaned, removed / rate
