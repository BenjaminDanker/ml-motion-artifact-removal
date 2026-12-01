"""Benchmark input fingerprints."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import simulation.hrf
import simulation.randomized
from benchmark.settings import BenchmarkConfig


def _simulation_code_digest() -> str:
    """Change the fingerprint when the simulation code changes."""
    digest = hashlib.sha256()
    for module in (simulation.hrf, simulation.randomized):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def input_id(config: BenchmarkConfig, paths: Iterable[Path]) -> str:
    """Fingerprint settings and raw-file metadata like the HbO cache."""
    root = config.paths.raw_data_dir
    files = []
    for path in paths:
        stat = path.stat()
        files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    settings = asdict(config)
    settings.pop("paths")
    manifest = json.dumps(
        [str(root.resolve()), settings, files, _simulation_code_digest()],
        sort_keys=True,
    )
    return hashlib.sha256(manifest.encode()).hexdigest()[:12]
