"""Configure third-party packages before they are imported."""

from importlib.util import find_spec
from pathlib import Path


def configure_pysnirf2_logging() -> None:
    """Let pysnirf2 write its log inside its installed package."""
    spec = find_spec("snirf")
    if spec is None or spec.origin is None:
        return

    log_path = Path(spec.origin).parent / "pysnirf2.log"
    try:
        log_path.touch(exist_ok=False)
    except OSError:
        # Keep an existing log intact and tolerate read-only installations.
        pass
