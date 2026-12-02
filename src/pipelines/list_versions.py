"""Show registered versions and the outputs present for each."""

from collections.abc import Iterable

from methods.base import Version


def main(versions: Iterable[Version]) -> None:
    """List versions without loading models or recordings."""
    for version in versions:
        results_dir = version.results_dir
        training_data = version.training_data_file
        files = {
            "shared HbO cache": version.preparation.hbo_cache_file,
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
        if version.trainable:
            files.update(
                {
                    "model.pt": version.checkpoint_file,
                    "training.json": results_dir / "training.json",
                    "loss_curve.png": results_dir / "loss_curve.png",
                }
            )
        present = [label for label, path in files.items() if path.is_file()]
        denoised_dir = results_dir / "denoised"
        if any(denoised_dir.glob("*_denoised.npz")):
            present.append("denoised/")
        print(
            f"{version.name} | family: {version.family} | "
            f"trainable: {'yes' if version.trainable else 'no'} | "
            f"outputs: {', '.join(present) or '(none)'}"
        )
