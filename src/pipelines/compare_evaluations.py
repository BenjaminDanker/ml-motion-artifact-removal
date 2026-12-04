"""Write and print a Markdown comparison of benchmark evaluation reports."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmark.settings import (
    BENCHMARK_V1, BENCHMARK_V3, BENCHMARK_V4, BENCHMARK_V5, BENCHMARK_V6,
    BENCHMARK_V7,
)
from config import RESULTS_DIR
from datasets import ds005929

MetricColumn = tuple[str, str, str, str]
_COLUMNS: tuple[MetricColumn, ...] = (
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
        "Real motion left in (movement/quiet power, closest to 1 is best, "
        "below 1 = over-damped)",
    ),
    (
        "real_motion", "clean_stretches_kept_r", ".3f",
        "Real clean stretches kept (r, 1 = untouched, higher is better)",
    ),
)
_RESPONSE_COLUMNS: tuple[MetricColumn, ...] = (
    (
        "semi_simulated", "hbo_amplitude_error_percent", ".2f",
        "HbO brain response added to real motion recordings "
        "(amplitude error, % of true, lower is better)",
    ),
    (
        "semi_simulated", "hbr_amplitude_error_percent", ".2f",
        "HbR brain response added to real motion recordings "
        "(amplitude error, % of true, lower is better)",
    ),
)
_DETECTION_COLUMNS: tuple[MetricColumn, ...] = (
    (
        "detection", "hbo_auc", ".3f",
        "HbO response detection in real motion, ROC AUC "
        "(0.5 = chance, 1 = perfect, higher is better)",
    ),
    (
        "detection", "hbo_tpr_at_5pct_fpr", ".3f",
        "HbO responses detected at 5% false alarms (fraction, higher is better)",
    ),
    (
        "detection", "hbr_auc", ".3f",
        "HbR response detection in real motion, ROC AUC "
        "(0.5 = chance, 1 = perfect, higher is better)",
    ),
    (
        "detection", "hbr_tpr_at_5pct_fpr", ".3f",
        "HbR responses detected at 5% false alarms (fraction, higher is better)",
    ),
)
_NATURAL_COLUMNS: tuple[MetricColumn, ...] = (
    (
        "natural_motion", "motion_left_in", ".3f",
        "Natural motion left in, IMU-marked "
        "(movement/quiet power, closest to 1 is best)",
    ),
    (
        "natural_motion", "clean_stretches_kept_r", ".3f",
        "Natural clean stretches kept, IMU-marked (r, higher is better)",
    ),
    *(
        (
            "natural_motion", f"{chromo.lower()}_amplitude_error_percent", ".2f",
            f"{chromo} response added to natural motion "
            "(amplitude error, % of true, lower is better)",
        )
        for chromo in ("HbO", "HbR")
    ),
    *(
        column
        for chromo in ("HbO", "HbR")
        for column in (
            (
                "natural_motion", f"{chromo.lower()}_auc", ".3f",
                f"{chromo} response detection in natural motion, ROC AUC "
                "(higher is better)",
            ),
            (
                "natural_motion", f"{chromo.lower()}_tpr_at_5pct_fpr", ".3f",
                f"{chromo} responses detected in natural motion at 5% false alarms "
                "(fraction, higher is better)",
            ),
        )
    ),
)


def _row(
    name: str,
    metrics: dict[str, Any],
    label: str,
    columns: tuple[MetricColumn, ...],
    group: str | None,
    grouping: str,
) -> str:
    cells = [name]
    for part, metric, spec, _ in columns:
        scores = metrics[part]
        if group is not None:
            scores = scores[grouping][group]
        value = scores[label][metric]
        cells.append(format(value, spec) if value is not None else "—")
    return "| " + " | ".join(cells) + " |"


def _table(
    reports: list[dict[str, Any]],
    columns: tuple[MetricColumn, ...],
    group: str | None = None,
    *,
    grouping: str = "per_dataset",
) -> list[str]:
    headers = ["Version", *(header for _, _, _, header in columns)]
    baseline = _row(
        "Uncorrected input", reports[0]["metrics"], "uncorrected",
        columns, group, grouping,
    )
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        baseline,
        *(
            _row(
                report["version"], report["metrics"], "output", columns, group, grouping
            )
            for report in reports
        ),
    ]


def _sensor_checked_columns(
    columns: tuple[MetricColumn, ...], parts: tuple[str, ...] | None = None,
) -> tuple[MetricColumn, ...]:
    return tuple(
        (part, metric, spec, header.replace(" (", ", sensor-checked (", 1))
        if parts is None or part in parts else (part, metric, spec, header)
        for part, metric, spec, header in columns
    )


def main(
    versions: Sequence[str] = (),
    results_root: Path = RESULTS_DIR,
    *,
    benchmark: str = BENCHMARK_V3.name,
) -> None:
    """Compare selected reports or discover all reports in the results root."""
    filename = f"evaluation_{benchmark}.json"
    if versions:
        directories = [results_root / version for version in dict.fromkeys(versions)]
    else:
        found = {path.parent for path in results_root.glob(f"*/{filename}")}
        if benchmark == BENCHMARK_V1.name:
            found.update(path.parent for path in results_root.glob("*/evaluation.json"))
        directories = sorted(found)
    if not directories:
        raise FileNotFoundError(
            f"No {benchmark} evaluation reports found under {results_root}."
        )
    reports = []
    for directory in directories:
        path = directory / filename
        if benchmark == BENCHMARK_V1.name and not path.is_file():
            legacy = directory / "evaluation.json"
            if legacy.is_file():
                path = legacy
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing evaluation report {path}. "
                f"Run `uv run main.py evaluate {directory.name} "
                f"--benchmark {benchmark}` first."
            )
        reports.append(json.loads(path.read_text(encoding="utf-8")))

    benchmarks = {report.get("benchmark") for report in reports}
    if benchmarks != {benchmark}:
        names = ", ".join(sorted(name or "(unrecorded)" for name in benchmarks))
        raise ValueError(
            f"Cannot compare reports from different benchmarks ({names})."
        )
    inputs = reports[0].get("benchmark_inputs")
    if any(report.get("benchmark_inputs") != inputs for report in reports[1:]):
        raise ValueError(
            f"Reports for {benchmark} use different benchmark inputs. Evaluate again."
        )

    sections = (("simulated", "Simulated"), ("real_motion", "Real motion"))
    all_columns = _COLUMNS
    natural = benchmark in (BENCHMARK_V6.name, BENCHMARK_V7.name)
    if benchmark in (BENCHMARK_V4.name, BENCHMARK_V5.name) or natural:
        sections += (("semi_simulated", "Semi-simulated real motion"),)
        all_columns += _RESPONSE_COLUMNS
    if benchmark == BENCHMARK_V5.name or natural:
        sections += (("detection", "Response detection in real motion"),)
        all_columns += _DETECTION_COLUMNS
    sensor_checked = benchmark == BENCHMARK_V7.name
    pooled_columns = (
        # Pooled real-motion parts include ds005929, which has no usable gyroscope.
        _sensor_checked_columns(all_columns, ("simulated", "simulated_hbr"))
        if sensor_checked else all_columns
    )
    if natural:
        pooled_columns += _NATURAL_COLUMNS
    lines = [f"# Comparison on {benchmark}", "", *_table(reports, pooled_columns)]
    for part, title in sections:
        columns = tuple(column for column in all_columns if column[0] == part)
        for dataset in sorted(reports[0]["metrics"][part].get("per_dataset", {})):
            dataset_columns = (
                _sensor_checked_columns(columns)
                if sensor_checked and dataset != ds005929.NAME else columns
            )
            lines.extend([
                "", f"## {title} · {dataset}", "",
                *_table(reports, dataset_columns, dataset),
            ])
    if natural:
        for task in ("rest", "movie"):
            lines.extend([
                "", f"## Natural motion · {task}", "",
                *_table(reports, _NATURAL_COLUMNS, task, grouping="per_task"),
            ])
    table = "\n".join(lines) + "\n"
    (results_root / f"comparison_{benchmark}.md").write_text(table, encoding="utf-8")
    print(table, end="")
