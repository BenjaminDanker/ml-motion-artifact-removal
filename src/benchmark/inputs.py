"""Benchmark input fingerprints."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

import simulation.hrf
import simulation.randomized
from benchmark.settings import BenchmarkConfig, BenchmarkV3Config
from datasets import ds007420
from datasets.bids import file_manifest


def _simulation_code_digest(config: BenchmarkConfig) -> str:
    """Change the fingerprint when the simulation code changes."""
    digest = hashlib.sha256()
    for module in (simulation.hrf, simulation.randomized):
        digest.update(Path(module.__file__).read_bytes())
    if isinstance(config, BenchmarkV3Config):
        source = Path(__file__).resolve().parents[1]
        for name in (
            "benchmark/simulated.py", "benchmark/motion.py",
            "datasets/bids.py", "datasets/ds007420.py", "datasets/ds006377.py",
            "datasets/ds005929.py", "datasets/snirf.py", "training/splits.py",
            "preprocessing/dataset_loading.py", "preprocessing/hbo_conversion.py",
            "preprocessing/hemoglobin.py", "preprocessing/resampling.py",
            "simulation/run.py", "simulation/run_motion.py",
        ):
            digest.update((source / name).read_bytes())
    return digest.hexdigest()


def input_id(
    config: BenchmarkConfig, paths: Iterable[Path], dataset: str = ds007420.NAME
) -> str:
    """Fingerprint settings and raw-file metadata like the HbO cache."""
    root = config.paths.dataset_root(dataset)
    files = file_manifest(root, paths)
    settings = asdict(config)
    settings.pop("paths")
    manifest = json.dumps(
        [str(root.resolve()), settings, files, _simulation_code_digest(config)],
        sort_keys=True,
    )
    return hashlib.sha256(manifest.encode()).hexdigest()[:12]


def grouped_input_id(
    config: BenchmarkConfig, paths: Mapping[str, Iterable[Path]]
) -> str:
    """Fingerprint inputs from multiple roots, including their dataset identities."""
    manifest = [
        (dataset, input_id(config, files, dataset))
        for dataset, files in paths.items()
    ]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()[:12]
