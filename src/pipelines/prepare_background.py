"""Prepare and share variable-length sequence backgrounds."""

import hashlib
import json
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from benchmark.settings import BenchmarkConfig
from datasets import ds006377, rest_movie_working_memory
from datasets.bids import file_manifest
from methods.sequence import SequenceVersion
from pipelines.prepared_data import check_prepared_split
from pipelines.reporting import write_report
from preprocessing.dataset_loading import (
    load_resting_state_runs,
    rest_input_paths,
    rest_run_paths,
)
from preprocessing.hbo_cache import load_hbo_cache, save_hbo_cache
from training.background import RaggedBackground, save_background
from training.splits import (
    SignalSplit, save_split, split_ds006377, split_rest_movie_working_memory,
    split_signals,
)


def _remove_empty_subjects(
    split: SignalSplit, dataset: str, run_subjects: np.ndarray,
) -> SignalSplit:
    """Keep existing assignments for subjects with surviving background rows."""
    train = split.train_subjects[np.isin(split.train_subjects, split.signal_subjects)]
    validation = split.validation_subjects[
        np.isin(split.validation_subjects, split.signal_subjects)
    ]
    if not train.size or not validation.size:
        subset = "training" if not train.size else "validation"
        raise ValueError(
            f"No {dataset} {subset} subjects have sensor-checked background."
        )
    lost = np.setdiff1d(run_subjects, split.signal_subjects)
    return replace(
        split, train_subjects=train, validation_subjects=validation,
        test_subjects=split.test_subjects[~np.isin(split.test_subjects, lost)],
    )


def prepare_background(version: SequenceVersion, benchmark: BenchmarkConfig) -> None:
    """Resample each run independently and record the per-dataset splits."""
    start = perf_counter()
    config = version.preparation
    datasets = version.background_datasets
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Specify at least one background dataset without duplicates.")
    rate = version.background_sampling_rate_hz
    preprocessing = replace(config.preprocessing, target_sampling_rate_hz=rate)
    rows, subject_numbers, row_datasets = [], [], []
    hbr_rows, run_numbers, channel_labels, wavelengths = [], [], [], []
    splits: dict[str, SignalSplit] = {}
    report_datasets = {}
    require_sensor = version.imu_clean_background and version.imu_require_sensor
    if version.imu_clean_background:
        from methods.registry import REGISTRY
        from training.imu_background import clean_background

        source = version if version.training is not None else (
            REGISTRY.lookup(version.checkpoint_version)
        )
        if not isinstance(source, SequenceVersion) or source.training is None:
            raise ValueError("IMU background cleaning requires a training crop length.")
        crop_length = source.training.crop_length
    for name in datasets:
        root = config.paths.dataset_root(name)
        eligible_subjects = None
        if name == rest_movie_working_memory.NAME:
            eligible = split_rest_movie_working_memory(root)
            eligible_subjects = (
                *eligible.train_subjects, *eligible.validation_subjects
            )
        paths = rest_run_paths(name, root, preprocessing, eligible_subjects)
        manifest = file_manifest(root, rest_input_paths(name, paths))
        key = hashlib.sha256(json.dumps(
            [str(root.resolve()), asdict(preprocessing), manifest, "per_run"],
            sort_keys=True,
        ).encode()).hexdigest()[:12]
        cache_file = config.paths.processed_root / "hbo" / f"{name}-ragged-{key}.npz"
        use_cache = cache_file.is_file() and not config.rerun_preprocessing
        if use_cache:
            runs = load_hbo_cache(cache_file)
            use_cache = all(run.hbr is not None for run in runs)
        if not use_cache:
            runs = load_resting_state_runs(
                root, preprocessing, subjects=eligible_subjects,
                dataset=name, preserve_lengths=True,
                include_hbr=True,
            )
            save_hbo_cache(cache_file, runs)

        run_subjects = np.array([run.subject_number for run in runs])
        report_datasets[name] = {
            "source": "cache" if use_cache else "snirf",
            "hbo_cache_file": str(cache_file),
            "runs": len(runs),
        }
        if version.imu_clean_background:
            cleaned = clean_background(
                runs, paths, name, crop_length, require_sensor=require_sensor
            )
            runs = cleaned.runs
            if require_sensor:
                dropped_seconds = cleaned.sensorless_samples / rate
                report_datasets[name].update(
                    imu_sensorless_runs=cleaned.sensorless_runs,
                    imu_sensorless_seconds=dropped_seconds,
                )
                print(
                    f"{name}: dropped {cleaned.sensorless_runs} runs "
                    f"({dropped_seconds:.2f} s) with no usable gyroscope."
                )
            if not runs:
                if require_sensor:
                    raise ValueError(f"No {name} sensor-checked runs fit a clean crop.")
                raise ValueError(f"No {name} background runs fit a clean crop.")
            removed = cleaned.removed_samples / rate
            report_datasets[name].update(
                imu_removed_seconds=removed, retained_stretches=len(runs)
            )
            print(f"{name}: removed {removed:.2f} s during IMU background cleaning.")
        subjects = np.repeat(
            [run.subject_number for run in runs], [run.hbo.shape[1] for run in runs]
        )
        if name == ds006377.NAME:
            splits[name] = split_ds006377(root, subjects)
        elif name == rest_movie_working_memory.NAME:
            splits[name] = split_rest_movie_working_memory(root, subjects)
        else:
            split = config.split
            splits[name] = split_signals(
                subjects, split.train_fraction, split.val_fraction, split.random_seed,
                subjects=run_subjects if version.imu_clean_background else None,
            )
        if require_sensor:
            splits[name] = _remove_empty_subjects(splits[name], name, run_subjects)
        report_datasets[name]["signals"] = subjects.size
        subject_numbers.extend(subjects)
        row_datasets.extend([name] * subjects.size)
        rows.extend(row for run in runs for row in run.hbo.T)
        hbr_rows.extend(row for run in runs for row in run.hbr.T)
        run_numbers.extend(
            run.run_number for run in runs for _ in range(run.hbo.shape[1])
        )
        channel_labels.extend(label for run in runs for label in run.channel_labels)
        wavelengths.extend(
            run.wavelengths for run in runs for _ in range(run.hbo.shape[1])
        )

    check_prepared_split(version, splits, benchmark)
    banks = version.load_artifact_banks(splits, prepare=True)
    background = RaggedBackground(
        np.concatenate(rows),
        np.concatenate(([0], np.cumsum([row.size for row in rows]))),
        np.array(subject_numbers),
        np.array(row_datasets),
        rate,
        hbr=np.concatenate(hbr_rows),
        run_numbers=np.array(run_numbers),
        channel_labels=np.array(channel_labels),
        wavelengths=np.array(wavelengths),
    )
    save_background(background, version.training_data_file)
    save_split(splits, version.data_split_file)
    elapsed = perf_counter() - start
    report: dict[str, object] = {
        "benchmark": benchmark.name,
        "sampling_rate_hz": rate,
        "datasets": report_datasets,
        "timings": {"pipeline_seconds": elapsed},
    }
    if banks:
        report["artifact_banks"] = {
            name: {"cache_file": str(path), **bank.summary()}
            for name, (bank, path) in banks.items()
        }
    write_report(version, "preparation", report)
    print(
        f"Prepared {len(rows)} signals from {', '.join(datasets)} "
        f"at {rate:.3f} Hz in {elapsed:.2f} s."
    )
