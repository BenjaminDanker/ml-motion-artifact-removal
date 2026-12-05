"""Download public benchmark data from pinned OpenNeuro snapshots."""

import argparse
import subprocess
from pathlib import Path

OPENNEURO_CLIENT = "openneuro-py==2026.9.1"
SNAPSHOTS = {
    "ds007420": "1.0.5",
    "ds006377": "1.0.2",
    "ds005929": "1.0.1",
}
SAMPLE_PATH = "sub-174/ses-03/nirs/sub-174_ses-03_task-Motion_nirs.snirf"


def main(arguments: list[str], project: Path) -> None:
    """Fetch one dataset, all public datasets, or one example recording."""
    parser = argparse.ArgumentParser(prog="uv run main.py data")
    parser.add_argument("action", choices=["download"])
    parser.add_argument("target", choices=["sample", *SNAPSHOTS, "all"])
    parser.add_argument("--output-dir", type=Path, help="parent directory for the downloads")
    args = parser.parse_args(arguments)

    sample_only = args.target == "sample"
    default_parent = project / "data" / ("examples" if sample_only else "raw")
    parent = args.output_dir or default_parent
    if sample_only:
        datasets = ["ds007420"]
    elif args.target == "all":
        datasets = list(SNAPSHOTS)
    else:
        datasets = [args.target]

    try:
        parent.mkdir(parents=True, exist_ok=True)
        for dataset in datasets:
            destination = parent / dataset
            if destination.exists() or destination.is_symlink():
                print(f"Already present: {destination}")
                continue

            # Keep partial downloads separate so the benchmark never reads them.
            staging = parent / f".{dataset}.download"
            command = [
                "uvx", "--from", OPENNEURO_CLIENT, "openneuro-py", "download",
                "--dataset", dataset, "--tag", SNAPSHOTS[dataset],
                "--target-dir", str(staging),
            ]
            if sample_only:
                command += ["--include", SAMPLE_PATH]
            subprocess.run(command, check=True)
            expected_file = SAMPLE_PATH if sample_only else "dataset_description.json"
            if not (staging / expected_file).is_file():
                raise FileNotFoundError(f"Download did not produce {staging / expected_file}.")
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Another process created {destination}.")
            staging.rename(destination)
            downloaded = destination / SAMPLE_PATH if sample_only else destination
            print(f"Downloaded: {downloaded}")
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
