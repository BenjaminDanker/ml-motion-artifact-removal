"""Run the motion-artifact removal pipeline.

Usage:
    uv run main.py prepare   # SNIRF recordings -> simulated clean/noisy training pairs
    uv run main.py train     # train the LSTM and save the checkpoint and data split
    uv run main.py evaluate  # denoise and score the held-out test signals
    uv run main.py denoise PATH [PATH ...] [--output-dir DIR]
    uv run main.py all       # prepare, train, and evaluate in order
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage",
        choices=["prepare", "train", "evaluate", "denoise", "all"],
        help="pipeline stage to run",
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
        help="output directory for denoise (default results/denoised)",
    )
    args = parser.parse_intermixed_args()
    stage = args.stage
    if stage == "denoise" and not args.paths:
        parser.error("denoise requires at least one SNIRF file or folder path")
    if stage != "denoise":
        if args.paths:
            parser.error(f"{stage} does not accept paths. Only denoise accepts paths")
        if args.output_dir is not None:
            parser.error("--output-dir is only supported by denoise")

    # Import stage dependencies only when that stage runs.
    if stage in ("prepare", "all"):
        from pipelines import prepare_training_data

        prepare_training_data.main()
    if stage in ("train", "all"):
        from pipelines import train_denoiser

        train_denoiser.main()
    if stage in ("evaluate", "all"):
        from pipelines import evaluate_denoiser

        evaluate_denoiser.main()
    if stage == "denoise":
        from config import DenoisingConfig
        from pipelines import denoise_recordings

        config = DenoisingConfig()
        if args.output_dir is not None:
            config = replace(config, output_dir=args.output_dir)
        denoise_recordings.main(args.paths, config)


if __name__ == "__main__":
    main()
