"""Work around malformed fields in specific SNIRF exports."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import h5py

from third_party_setup import configure_pysnirf2_logging

if TYPE_CHECKING:
    from cedalion.dataclasses import Recording

configure_pysnirf2_logging()


def read_with_empty_landmark_fix(path: Path) -> "Recording":
    """Strip empty landmarks from a temporary copy before Cedalion reads it."""
    from cedalion import io

    with h5py.File(path, "r") as file:
        empty = [
            f"{name}/probe/{key}"
            for name in file if name.startswith("nirs")
            for key in ("landmarkPos2D", "landmarkPos3D")
            if f"{name}/probe/{key}" in file and file[f"{name}/probe/{key}"].size == 0
        ]
    if not empty:
        return io.read_snirf(path)[0]

    with TemporaryDirectory() as directory:
        copy = Path(directory) / path.name
        copyfile(path, copy)
        with h5py.File(copy, "r+") as file:
            for key in empty:
                del file[key]
        return io.read_snirf(copy)[0]
