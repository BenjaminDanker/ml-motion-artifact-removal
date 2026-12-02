"""Benchmark input fingerprints."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import simulation.hrf
import simulation.randomized
from benchmark.settings import (
    BenchmarkConfig,
    BenchmarkV3Config,
    BenchmarkV4Config,
    benchmark_settings,
)
from datasets import ds007420
from datasets.bids import file_manifest

# The opt-in wavelength draw changes two hashed files but leaves legacy v3
# inputs bitwise identical. Preserve its existing caches and report comparisons
# for this snapshot. Later changes to these sources get a new fingerprint.
_V3_CODE_DIGEST_ALIASES = {
    "16b6da672fbed29ac80c211cd658e9194d0a0222feef5e77e9180a2dfc120ac2":
        "4418624b8ed80db04ae6410bc303090405c973b08cede5fec6febce30f21f04b",
}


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
    if isinstance(config, BenchmarkV4Config):
        digest.update(Path(__file__).with_name("semi_simulated.py").read_bytes())
        return digest.hexdigest()
    code_id = digest.hexdigest()
    if (
        isinstance(config, BenchmarkV3Config)
        and not config.simulation.artifact_wavelength_pairs
    ):
        return _V3_CODE_DIGEST_ALIASES.get(code_id, code_id)
    return code_id


def input_id(
    config: BenchmarkConfig, paths: Iterable[Path], dataset: str = ds007420.NAME
) -> str:
    """Fingerprint settings and raw-file metadata like the HbO cache."""
    root = config.paths.dataset_root(dataset)
    files = file_manifest(root, paths)
    settings = benchmark_settings(config)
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
