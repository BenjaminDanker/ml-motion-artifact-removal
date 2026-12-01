"""Run a named motion-artifact removal version or list available versions."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["prepare", "train", "evaluate", "denoise", "all", "list"],
        help="pipeline stage to run",
    )
    parser.add_argument(
        "version",
        metavar="VERSION",
        nargs="?",
        help="method version or unambiguous prefix (required except for list)",
    )
    parser.add_argument(
        "paths",
        metavar="PATH",
        type=Path,
        nargs="*",
        help="SNIRF files or folders searched recursively (denoise only)",
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        type=Path,
        help="output directory for denoise (default results/VERSION/denoised)",
    )
    args = parser.parse_intermixed_args()
    stage = args.stage
    if stage != "denoise" and args.output_dir is not None:
        parser.error("--output-dir is only supported by denoise")
    if stage == "list" and args.version is not None:
        parser.error("list does not accept a VERSION or paths")
    if stage != "denoise" and args.paths:
        parser.error(f"{stage} does not accept paths. Only denoise accepts paths")
    if stage != "list" and args.version is None:
        parser.error(
            f"{stage} requires a VERSION. Run `uv run main.py list` to see versions"
        )
    if stage == "denoise" and not args.paths:
        parser.error("denoise requires at least one SNIRF file or folder path")

    from methods.registry import REGISTRY

    if stage == "list":
        from pipelines import list_versions

        list_versions.main(REGISTRY.versions())
        return
    try:
        version = REGISTRY.lookup(args.version)
    except ValueError as error:
        parser.error(str(error))

    # Import stage dependencies only when that stage runs.
    if stage in ("prepare", "all"):
        from pipelines import prepare_training_data

        prepare_training_data.main(version)
    if stage == "train" or (stage == "all" and version.trainable):
        from pipelines import train_denoiser

        train_denoiser.main(version)
    if stage in ("evaluate", "all"):
        from pipelines import evaluate_denoiser

        evaluate_denoiser.main(version)
    if stage == "denoise":
        from pipelines import denoise_recordings

        denoise_recordings.main(version, args.paths, args.output_dir)


if __name__ == "__main__":
    main()
