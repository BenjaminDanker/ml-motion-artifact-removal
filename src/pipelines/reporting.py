"""Write stage reports with version settings and Git provenance."""

import json
import subprocess
from dataclasses import asdict

from config import REPO_ROOT
from methods.base import Version
from methods.sequence import SequenceVersion


def _git_output(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_report(version: Version, stage: str, report: dict[str, object]) -> None:
    """Save a JSON report with all settings used by the version."""
    settings = asdict(version)
    if version.checkpoint_source is None:
        settings.pop("checkpoint_source")
    if isinstance(version, SequenceVersion):
        for key, default in (
            ("artifact_bank", None), ("input_mode", "noisy"),
            ("windowed_inference", False),
            ("channels_per_crop", None), ("temporal_attention", False),
            ("output_low_pass_hz", None), ("motion_gate", None),
            ("run_simulation", None),
            ("imu_clean_background", False),
            ("imu_require_sensor", False),
        ):
            if settings.get(key) == default:
                settings.pop(key, None)
        simulation = settings.get("run_simulation")
        if simulation and simulation["artifact_rate_scale_range"] == (1.0, 1.0):
            simulation.pop("artifact_rate_scale_range")
        training = settings["training"]
        if training is not None:
            if not training["step_seeded_batches"]:
                training.pop("step_seeded_batches")
            if training["cosine_warmup_steps"] is None:
                training.pop("cosine_warmup_steps")
                training.pop("cosine_min_learning_rate")
    name = settings.pop("name")
    family = settings.pop("family")
    head = _git_output("rev-parse", "HEAD")
    status = (
        _git_output("status", "--porcelain", "--untracked-files=normal")
        if head is not None
        else None
    )
    contents = {
        "version": name,
        "family": family,
        "settings": settings,
        "git": {"head": head, "dirty": bool(status) if status is not None else None},
        **report,
    }
    version.results_dir.mkdir(parents=True, exist_ok=True)
    (version.results_dir / f"{stage}.json").write_text(
        json.dumps(contents, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
