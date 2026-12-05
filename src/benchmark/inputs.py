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
    BenchmarkV5Config,
    BenchmarkV6Config,
    BenchmarkV7Config,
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

# Sharing the design and GLM with v5 preserves v4's existing inputs and fits.
_V4_CODE_DIGEST_ALIASES = {
    "5fa3646314bbc701a181b66bbd3a1fe79335928eb4adb2d6058ceb404e5ffe5d":
        "e4f92a9a2f911cabdf93e299aeaaa25c72434252e11e64385a68b2a950409bbd",
}

# The density opt-in leaves all default inputs bitwise identical.
_DENSITY_CODE_DIGEST_ALIASES = {
    "45393a06f8311beef7ca33a01d7dbd95b36d3a30fad0c692b879637c4086023f":
        "7f18e31481c43c3a974cdf21bd35991699508e2f8cd4bd64d34e80898dcb7a6d",
    "5fca5908cdbbb05f108840a432c7a0f1f4c64f9cb207dd65cba75be5b9f4600a":
        "16b6da672fbed29ac80c211cd658e9194d0a0222feef5e77e9180a2dfc120ac2",
    "e4f92a9a2f911cabdf93e299aeaaa25c72434252e11e64385a68b2a950409bbd":
        "672bb7b056a2ea9dd887649bff703763114a899e22942a18ebea94055a5696da",
}

# The opt-in natural-motion and IMU preparation paths leave legacy inputs unchanged.
_IMU_CODE_DIGEST_ALIASES = {
    "f476026537f0ee07049db69ae46e1fb5d72e2c51a682446f2729cb1f3bf438a2":
        "5fca5908cdbbb05f108840a432c7a0f1f4c64f9cb207dd65cba75be5b9f4600a",
    "34885c7e503ee09845564382addd8d22dede92460dcf01b7a010afc25791d8f6":
        "5fa3646314bbc701a181b66bbd3a1fe79335928eb4adb2d6058ceb404e5ffe5d",
    "68954a572503cf8478b5f89ce5263700824fe9c715f0b8a846ccf40a03c99990":
        "76958ad2c42eaa62040b841fcdf35b02a2efb440bcf5ee42ca27065884e98787",
}

# Sensor checks are opt-in. Keep the original digests for v3 through v6.
_SENSOR_CHECK_CODE_DIGEST_ALIASES = {
    "6a4c242d2f4abce68b92875bb85bda28ba664f6c459502e2ea59d943863ca19d":
        "f476026537f0ee07049db69ae46e1fb5d72e2c51a682446f2729cb1f3bf438a2",
    "66f4ab56830ab4131962e8a012eb54493e6b102226836f905bca6e039f7427b6":
        "34885c7e503ee09845564382addd8d22dede92460dcf01b7a010afc25791d8f6",
    "a9b9217a21e68334c73b98ec1e1ca89eacba4edcf30c3e5686d1e292aa67680d":
        "68954a572503cf8478b5f89ce5263700824fe9c715f0b8a846ccf40a03c99990",
    "4adfadd1040a34ef79b5d713576674c24783ea12d18153b43199b15d9df0902b":
        "ba68cacc9c26448833138e5ca2c5525b11b153507451d66905aa2abfc6bf75e5",
}

# Optional inference-only motion metadata and discovery of native BIDS session
# directories leave the resolved legacy inputs unchanged. Paths and contents
# are still fingerprinted separately, including when using a new layout.
_BIDS_LAYOUT_CODE_DIGEST_ALIASES = {
    "cea5f98e34d54f85b14379e13cda5ec1815e3b00a0f907c9245f4330dd520c5f":
        "6a4c242d2f4abce68b92875bb85bda28ba664f6c459502e2ea59d943863ca19d",
    "06aaf4c63287a143a01677e0fa69033a876952019ff9889f228441ee06e02885":
        "66f4ab56830ab4131962e8a012eb54493e6b102226836f905bca6e039f7427b6",
    "ac695b09f7150ce0cfbd48b0401ecff4377d46cc087d1f6fe97247e349ca581a":
        "a9b9217a21e68334c73b98ec1e1ca89eacba4edcf30c3e5686d1e292aa67680d",
    "8f88e4e5d45d016b9bb2bd33d0765d39bd24d70a903162970b7f388a7a7eb075":
        "4adfadd1040a34ef79b5d713576674c24783ea12d18153b43199b15d9df0902b",
    "370c55ecc350bb6c9597cb08f7ed67f9cd2f984c7c5c0810cafeb9a54f009171":
        "eb7d6044e2ec11d28f26967c433094dae7faf34a6492aeca0e3bb15b3aa36f60",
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
    if isinstance(config, BenchmarkV5Config):
        digest.update(Path(__file__).with_name("detection.py").read_bytes())
    if isinstance(config, BenchmarkV6Config):
        for name in (
            "benchmark/natural_motion.py", "benchmark/motion_metrics.py",
            "benchmark/evaluation.py", "datasets/rest_movie_working_memory.py",
            "datasets/imu.py",
        ):
            digest.update((source / name).read_bytes())
        if isinstance(config, BenchmarkV7Config):
            digest.update((source / "training/imu_background.py").read_bytes())
    code_id = digest.hexdigest()
    code_id = _BIDS_LAYOUT_CODE_DIGEST_ALIASES.get(code_id, code_id)
    if isinstance(config, BenchmarkV7Config):
        return code_id
    code_id = _SENSOR_CHECK_CODE_DIGEST_ALIASES.get(code_id, code_id)
    if isinstance(config, BenchmarkV6Config):
        return code_id
    code_id = _IMU_CODE_DIGEST_ALIASES.get(code_id, code_id)
    if isinstance(config, BenchmarkV4Config) and not isinstance(
        config, BenchmarkV5Config
    ):
        code_id = _V4_CODE_DIGEST_ALIASES.get(code_id, code_id)
    if config.simulation.artifact_rate_scale_range == (1.0, 1.0):
        code_id = _DENSITY_CODE_DIGEST_ALIASES.get(code_id, code_id)
    if (
        isinstance(config, BenchmarkV3Config)
        and not isinstance(config, BenchmarkV4Config)
        and not config.simulation.artifact_wavelength_pairs
    ):
        return _V3_CODE_DIGEST_ALIASES.get(code_id, code_id)
    return code_id


def input_id(
    config: BenchmarkConfig, paths: Iterable[Path], dataset: str = ds007420.NAME
) -> str:
    """Fingerprint settings and raw inputs in the supplied order."""
    root = config.paths.dataset_root(dataset)
    settings = benchmark_settings(config)
    settings.pop("paths")
    files: list[tuple[str, str]] | list[tuple[str, int, int]]
    if isinstance(config, BenchmarkV7Config):
        root_id = dataset
        files = _content_manifest(root, paths)
    else:
        root_id = str(root.resolve())
        files = file_manifest(root, paths)
    manifest = json.dumps(
        [root_id, settings, files, _simulation_code_digest(config)],
        sort_keys=True,
    )
    return hashlib.sha256(manifest.encode()).hexdigest()[:12]


def _content_manifest(root: Path, paths: Iterable[Path]) -> list[tuple[str, str]]:
    files = []
    for path in paths:
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        files.append((path.relative_to(root).as_posix(), digest))
    return files


def grouped_input_id(
    config: BenchmarkConfig, paths: Mapping[str, Iterable[Path]]
) -> str:
    """Fingerprint inputs from multiple roots, including their dataset identities."""
    manifest = [
        (dataset, input_id(config, files, dataset))
        for dataset, files in paths.items()
    ]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()[:12]
