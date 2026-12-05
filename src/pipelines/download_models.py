"""Install verified checkpoints from the public Hugging Face model collection."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TypedDict
from urllib.parse import quote
from urllib.request import urlopen

from methods.registry import REGISTRY

MAX_CONCURRENT_DOWNLOADS = 4
RELEASE_REPOSITORY = "SilverJunk08/ml-motion-artifact-removal"
RELEASE_REVISION = "9bd173c285130286e300cb45c1a6fa5487c4b895"


class CheckpointEntry(TypedDict):
    bytes: int
    sha256: str


class CheckpointManifest(TypedDict):
    checkpoints: dict[str, CheckpointEntry]


def _matches_manifest(path: Path, entry: CheckpointEntry) -> bool:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    return checksum == entry["sha256"]


def _install_checkpoint(
    name: str, destination: Path, entry: CheckpointEntry,
    release_url: str | None,
) -> None:
    if _matches_manifest(destination, entry):
        print(f"Already verified: {destination}")
        return
    if destination.exists():
        raise ValueError(
            f"{destination} differs from the release checkpoint. "
            "Move it aside to install the release copy."
        )
    if release_url is None:
        raise ValueError(
            f"{destination} is missing. Use --repository {RELEASE_REPOSITORY} to download it."
        )

    url = f"{release_url}/results/{name}/model.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        candidate = Path(staging) / destination.name
        with urlopen(url, timeout=60) as response, candidate.open("wb") as checkpoint:
            shutil.copyfileobj(response, checkpoint)
        if not _matches_manifest(candidate, entry):
            raise ValueError(f"Downloaded checkpoint failed verification: {name}.")

        # Install the verified file in one step without replacing a concurrent write.
        try:
            destination.hardlink_to(candidate)
        except FileExistsError:
            if not _matches_manifest(destination, entry):
                raise ValueError(f"A different checkpoint appeared at {destination}.") from None
    print(f"Installed: {destination}")


def main(arguments: list[str], manifest_path: Path) -> None:
    """Run the model download command for one version or the whole collection."""
    parser = argparse.ArgumentParser(prog="uv run main.py model")
    parser.add_argument("action", choices=["download"])
    parser.add_argument("target", metavar="VERSION_OR_ALL")
    parser.add_argument(
        "--repository", metavar="OWNER/REPO", help="public Hugging Face model repository",
    )
    parser.add_argument("--revision", help="Hugging Face revision")
    args = parser.parse_args(arguments)

    try:
        if args.target != "all":
            version = REGISTRY.lookup(args.target)
            if not version.uses_checkpoint:
                print(f"{version.name} uses no checkpoint.")
                return
            checkpoint_names = [version.checkpoint_version]

        release_url = None
        manifest: CheckpointManifest
        if args.repository is None and args.revision is None and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
        else:
            repository = args.repository or RELEASE_REPOSITORY
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository, re.ASCII):
                raise ValueError("Use --repository OWNER/REPO.")
            default_revision = RELEASE_REVISION if repository == RELEASE_REPOSITORY else "main"
            revision = quote(args.revision or default_revision, safe="")
            release_url = f"https://huggingface.co/{repository}/resolve/{revision}"
            with urlopen(f"{release_url}/model-checkpoints.json", timeout=60) as response:
                manifest = json.load(response)

        entries = manifest["checkpoints"]
        if args.target == "all":
            checkpoint_names = list(entries)
        versions = {version.name: version for version in REGISTRY.versions()}
        destinations = []
        for name in checkpoint_names:
            entry = entries.get(name)
            if entry is None:
                raise ValueError(f"No checkpoint in the release manifest for {name}.")
            version = versions.get(name)
            if version is None:
                raise ValueError(f"Unknown checkpoint version in the release manifest: {name}.")
            destinations.append(version.checkpoint_file)

        install = partial(_install_checkpoint, release_url=release_url)
        if len(checkpoint_names) == 1:
            name = checkpoint_names[0]
            install(name, destinations[0], entries[name])
        elif checkpoint_names:
            with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_DOWNLOADS) as executor:
                downloads = executor.map(
                    install, checkpoint_names, destinations,
                    (entries[name] for name in checkpoint_names),
                )
                for _ in downloads:
                    pass
    except (ValueError, OSError) as error:
        parser.error(str(error))
