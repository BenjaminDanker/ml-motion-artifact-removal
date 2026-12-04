"""Load held-out rest and movie runs with motion marked by gyroscopes."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np

from benchmark.motion import ChromophoreMotionRecording
from benchmark.settings import BenchmarkV6Config
from config import PreprocessingConfig
from datasets import rest_movie_working_memory as dataset
from datasets.imu import recording_motion, resample_motion, within_seconds
from preprocessing.hbo_conversion import (
    HemoglobinRecording,
    convert_recording_to_hemoglobin,
    convert_run_to_hemoglobin,
)
from preprocessing.resampling import interpolate_hbo, uniform_time_grid


@dataclass(frozen=True)
class NaturalMotionRun:
    subject: int
    run: int
    recording_path: Path
    task: Literal["rest", "movie"]
    dataset: ClassVar[str] = dataset.NAME


def find_natural_motion_runs(config: BenchmarkV6Config) -> list[NaturalMotionRun]:
    """Require two rest and two movie runs for each held-out subject."""
    root = config.paths.dataset_root(dataset.NAME)
    subjects = config.test_subjects(dataset.NAME, root)
    runs = []
    for task, discover in (("rest", dataset.rest_runs), ("movie", dataset.movie_runs)):
        sources = discover(root, subjects)
        for subject in subjects:
            numbers = sorted(run for person, run, _ in sources if person == subject)
            if numbers != [1, 2]:
                raise ValueError(
                    f"Expected two {task} runs for {dataset.NAME} sub-{subject}."
                )
        runs.extend(NaturalMotionRun(*source, task) for source in sources)
    return runs


def load_natural_motion(
    run: NaturalMotionRun, config: BenchmarkV6Config,
    preprocessing: PreprocessingConfig,
) -> tuple[ChromophoreMotionRecording, np.ndarray]:
    """Convert the selected block and align motion and Hb to the benchmark grid."""
    path = run.recording_path
    recording = dataset.read_recording(path)

    def convert(settings: PreprocessingConfig) -> HemoglobinRecording | None:
        if run.task == "rest":
            return convert_run_to_hemoglobin(
                path, settings, reader=lambda _: recording,
                rest_block_reader=dataset.rest_block,
            )
        return convert_recording_to_hemoglobin(
            path, settings, reader=lambda _: recording
        )

    reference = convert(config.motion_reference_preprocessing)
    preprocessed = (
        reference if preprocessing == config.motion_reference_preprocessing
        else convert(preprocessing)
    )
    if reference is None or preprocessed is None:
        raise ValueError(f"No channels survived benchmark preprocessing in {path}.")
    if not np.array_equal(reference.channel_labels, preprocessed.channel_labels):
        raise ValueError(
            f"Benchmark reference and method channel labels differ in {path}."
        )
    native, mask = recording_motion(recording, config.imu_motion)
    if mask is None:
        raise ValueError(f"No gyroscope triplets found in {path}.")

    if run.task == "rest":
        rest_start, _ = dataset.rest_block(recording)
        first = np.searchsorted(
            recording["amp"].time.to_numpy(), rest_start, side="right"
        )
        origin = native[first]
    else:
        origin = native[0]
    start = reference.time[0]
    time = uniform_time_grid(reference.time[-1] - start, config.sampling_rate_hz)
    target = time + start
    movement = resample_motion(time + origin, native, mask)
    quiet = ~within_seconds(time + origin, native[mask], config.quiet_margin_sec)
    onsets = time[movement & ~np.r_[False, movement[:-1]]]
    return ChromophoreMotionRecording(
        time, reference.channel_labels,
        interpolate_hbo(reference.time, reference.hbo, target).T,
        interpolate_hbo(preprocessed.time, preprocessed.hbo, target).T,
        onsets, movement, quiet,
        interpolate_hbo(reference.time, reference.hbr, target).T,
        interpolate_hbo(preprocessed.time, preprocessed.hbr, target).T,
    ), preprocessed.wavelengths
