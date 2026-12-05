"""Run, compare, or list named motion-artifact removal versions."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    project = Path(__file__).resolve().parent
    if sys.argv[1:2] == ["model"]:
        from pipelines import download_models

        manifest = project / "results" / "model-checkpoints.json"
        download_models.main(sys.argv[2:], manifest)
        return
    if sys.argv[1:2] == ["data"]:
        from pipelines import download_data

        download_data.main(sys.argv[2:], project)
        return

    from benchmark.settings import BENCHMARKS, BENCHMARK_V3

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Use `uv run main.py model download VERSION_OR_ALL` to install checkpoints "
            "or `uv run main.py data download TARGET` to fetch recordings."
        ),
    )
    parser.add_argument(
        "stage",
        choices=["prepare", "train", "evaluate", "compare", "denoise", "all", "list"],
        help="evaluate scores a shared benchmark and compare summarizes its reports",
    )
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS,
        help=f"benchmark for evaluate, compare, or all (default {BENCHMARK_V3.name})",
    )
    parser.add_argument(
        "--lookahead", metavar="SEC", type=float,
        help="lookahead in seconds for live evaluation of sequence versions",
    )
    parser.add_argument(
        "--hop", metavar="SEC", type=float,
        help="block duration for live evaluation (default 1 second)",
    )
    parser.add_argument(
        "--twins", action="store_true",
        help="list trainable sensor-checked twins by training steps",
    )
    parser.add_argument(
        "--workers", metavar="N", type=int,
        help="batch simulation workers for step-seeded training (default 0)",
    )
    parser.add_argument(
        "version",
        metavar="VERSION",
        nargs="?",
        help="method version or unambiguous prefix (optional for compare, unused by list)",
    )
    parser.add_argument(
        "extra",
        metavar="VERSION_OR_PATH",
        nargs="*",
        help="more versions for compare or SNIRF files and folders for denoise",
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
    if args.benchmark is not None and stage not in ("evaluate", "compare", "all"):
        parser.error("--benchmark is only supported by evaluate, compare, and all")
    if stage != "evaluate" and (
        args.lookahead is not None or args.hop is not None
    ):
        parser.error("--lookahead and --hop are only supported by evaluate")
    if args.hop is not None and args.lookahead is None:
        parser.error("--hop requires --lookahead")
    if args.twins and stage != "list":
        parser.error("--twins is only supported by list")
    if args.workers is not None and stage != "train":
        parser.error("--workers is only supported by train")
    if stage == "list" and args.version is not None:
        parser.error("list does not accept a VERSION or paths")
    if stage not in ("denoise", "compare") and args.extra:
        parser.error(f"{stage} does not accept paths or additional versions")
    if stage not in ("list", "compare") and args.version is None:
        parser.error(
            f"{stage} requires a VERSION. Run `uv run main.py list` to see versions"
        )
    if stage == "denoise" and not args.extra:
        parser.error("denoise requires at least one SNIRF file or folder path")

    from methods.registry import REGISTRY

    benchmark = BENCHMARKS[args.benchmark] if args.benchmark else BENCHMARK_V3
    if stage == "list":
        from pipelines import list_versions

        list_versions.main(REGISTRY.versions(), twins=args.twins)
        return
    if stage == "compare":
        from pipelines import compare_evaluations

        try:
            names = [args.version, *args.extra] if args.version else []
            compare_evaluations.main(
                [REGISTRY.lookup(name).name for name in names], benchmark=benchmark.name
            )
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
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

        if args.workers is None:
            train_denoiser.main(version)
        else:
            try:
                train_denoiser.check_workers(version, args.workers)
            except ValueError as error:
                parser.error(str(error))
            train_denoiser.main(version, workers=args.workers)
    if stage in ("evaluate", "all"):
        from pipelines import evaluate_denoiser

        if args.lookahead is None:
            evaluate_denoiser.main(version, benchmark)
        else:
            from evaluation.streaming import StreamingConfig

            try:
                hop = 1.0 if args.hop is None else args.hop
                stream = StreamingConfig(args.lookahead, hop)
                evaluate_denoiser.check_streaming_version(version)
            except ValueError as error:
                parser.error(str(error))
            evaluate_denoiser.main(version, benchmark, stream=stream)
    if stage == "denoise":
        from pipelines import denoise_recordings

        denoise_recordings.main(
            version, [Path(path) for path in args.extra], args.output_dir
        )


if __name__ == "__main__":
    main()
