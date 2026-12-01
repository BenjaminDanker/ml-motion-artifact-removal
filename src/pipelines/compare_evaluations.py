"""Write and print a Markdown comparison of benchmark evaluation reports."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import RESULTS_DIR

_COLUMNS = (
    (
        "simulated", "offset_free_rmse_m_mm", ".3e",
        "Error vs clean, offset-free (M·mm, lower is better)",
    ),
    (
        "simulated", "near_artifacts_rmse_m_mm", ".3e",
        "Error near artifacts, offset-free (M·mm, lower is better)",
    ),
    (
        "simulated", "away_from_artifacts_rmse_m_mm", ".3e",
        "Error away from artifacts, offset-free (M·mm, lower is better)",
    ),
    (
        "simulated", "shape_pearson_r", ".3f",
        "Shape match with clean, r (−1 to 1, higher is better)",
    ),
    (
        "simulated", "hrf_amplitude_error_fraction", ".2%",
        "HRF amplitude error (% of true amplitude, lower is better)",
    ),
    (
        "real_motion", "motion_left_in", ".3f",
        "Real motion left in (movement/quiet power, closest to 1 is best; below 1 = over-damped)",
    ),
    (
        "real_motion", "clean_stretches_kept_r", ".3f",
        "Real clean stretches kept (r, 1 = untouched, higher is better)",
    ),
)


def _row(name: str, metrics: dict[str, Any], label: str) -> str:
    cells = [name]
    for part, metric, spec, _ in _COLUMNS:
        value = metrics[part][label][metric]
        cells.append(format(value, spec) if value is not None else "—")
    return "| " + " | ".join(cells) + " |"


def main(versions: Sequence[str] = (), results_root: Path = RESULTS_DIR) -> None:
    """Compare selected reports or discover all reports in the results root."""
    if versions:
        paths = [
            results_root / version / "evaluation.json"
            for version in dict.fromkeys(versions)
        ]
    else:
        paths = sorted(results_root.glob("*/evaluation.json"))
    if not paths:
        raise FileNotFoundError(f"No evaluation reports found under {results_root}.")
    reports = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing evaluation report {path}. "
                f"Run `uv run main.py evaluate {path.parent.name}` first."
            )
        reports.append(json.loads(path.read_text(encoding="utf-8")))

    benchmarks = {report.get("benchmark") for report in reports}
    if len(benchmarks) > 1:
        names = ", ".join(sorted(name or "(unrecorded)" for name in benchmarks))
        raise ValueError(
            f"Cannot compare reports from different benchmarks ({names})."
        )
    benchmark = reports[0].get("benchmark")
    if benchmark is None:
        raise ValueError("Reports lack a benchmark name. Evaluate the versions again.")
    inputs = reports[0].get("benchmark_inputs")
    if any(report.get("benchmark_inputs") != inputs for report in reports[1:]):
        raise ValueError(
            f"Reports for {benchmark} use different benchmark inputs. Evaluate again."
        )

    headers = ["Version", *(header for _, _, _, header in _COLUMNS)]
    lines = [
        f"# Comparison on {benchmark}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        _row("Uncorrected input", reports[0]["metrics"], "uncorrected"),
        *(_row(report["version"], report["metrics"], "output") for report in reports),
    ]
    table = "\n".join(lines) + "\n"
    (results_root / "comparison.md").write_text(table, encoding="utf-8")
    print(table, end="")
