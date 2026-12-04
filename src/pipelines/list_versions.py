"""Show registered versions and the outputs present for each."""

from collections.abc import Iterable

from methods.base import Version
from methods.sensor_checked import TWIN_SUFFIX
from methods.sequence import SequenceVersion


def main(versions: Iterable[Version], *, twins: bool = False) -> None:
    """List versions without loading models or recordings."""
    if twins:
        by_steps = sorted(
            (-version.training.num_steps, version.name)
            for version in versions
            if isinstance(version, SequenceVersion)
            and version.trainable
            and version.training is not None
            and version.name.endswith(TWIN_SUFFIX)
        )
        for _, name in by_steps:
            print(name)
        return
    for version in versions:
        results_dir = version.results_dir
        training_data = version.training_data_file
        files = {
            training_data.name: training_data,
            "data_split.npz": version.data_split_file,
            "preparation.json": results_dir / "preparation.json",
            "example_simulated_run.png": results_dir / "example_simulated_run.png",
            "denoised_benchmark.npz": version.denoised_benchmark_file,
            "denoised_benchmark_motion.npz": version.denoised_motion_file,
            "evaluation.json": results_dir / "evaluation.json",
            "example_denoising.png": results_dir / "example_denoising.png",
            "example_real_motion.png": results_dir / "example_real_motion.png",
        }
        if (
            not isinstance(version, SequenceVersion) or not version.uses_ragged_background
        ):
            files["shared HbO cache"] = version.preparation.hbo_cache_file
        if version.uses_checkpoint:
            files["model.pt"] = version.checkpoint_file
        if version.trainable:
            files.update(
                {
                    "training.json": results_dir / "training.json",
                    "loss_curve.png": results_dir / "loss_curve.png",
                }
            )
        present = [label for label, path in files.items() if path.is_file()]
        for pattern in ("evaluation_benchmark_*.json", "example_*_benchmark_*.png"):
            present.extend(path.name for path in sorted(results_dir.glob(pattern)))
        present.extend(
            path.name for path in sorted(version.processed_dir.glob(
                "denoised_*benchmark_*.npz"
            ))
        )
        denoised_dir = results_dir / "denoised"
        if any(denoised_dir.glob("*_denoised.npz")):
            present.append("denoised/")
        checkpoint = (
            f"checkpoint: {version.checkpoint_source} | "
            if version.checkpoint_source is not None else ""
        )
        inference = (
            "inference: windowed | "
            if isinstance(version, SequenceVersion) and version.windowed_inference
            else ""
        )
        print(
            f"{version.name} | family: {version.family} | "
            f"trainable: {'yes' if version.trainable else 'no'} | "
            f"{checkpoint}{inference}"
            f"outputs: {', '.join(present) or '(none)'}"
        )
