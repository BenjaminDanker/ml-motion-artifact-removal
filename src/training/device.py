"""Select a PyTorch device supported by the installed kernels."""

import torch


def _has_compatible_kernels(major: int, minor: int) -> bool:
    """True if the build has a same-major binary or older PTX the device can run.

    A cubin built for sm_XY runs on any sm_XZ with Z >= Y, and compute_XY PTX is
    JIT-compiled for any device of capability XY or newer.
    """
    for target in torch.cuda.get_arch_list():
        kind, _, version = target.partition("_")
        if not version.isdecimal():
            continue  # e.g. sm_90a: architecture-specific, not portable to other devices
        target_major, target_minor = int(version[:-1]), int(version[-1])
        if kind == "sm" and target_major == major and target_minor <= minor:
            return True
        if kind == "compute" and (target_major, target_minor) <= (major, minor):
            return True
    return False


def select_device(mode: str = "auto") -> torch.device:
    """Select compatible CUDA in auto mode, or honor an explicit device."""
    if mode not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be 'auto', 'cpu', or 'cuda'.")
    if mode == "cpu":
        print("Using CPU as configured.")
        return torch.device("cpu")

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        architecture = f"sm_{major}{minor}"
        if _has_compatible_kernels(major, minor):
            print(f"Using CUDA with supported architecture {architecture}.")
            return torch.device("cuda")
        reason = f"this PyTorch build lacks kernels for CUDA architecture {architecture}"
    else:
        reason = "CUDA is unavailable"

    if mode == "cuda":
        raise ValueError(f"Cannot use the configured CUDA device because {reason}.")
    print(f"Using CPU because {reason}.")
    return torch.device("cpu")
