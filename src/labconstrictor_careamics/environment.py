"""What the machine and the Python environment are (cells 8 and 11 of both notebooks), without IPython magics."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass
from importlib import metadata

REPORTED_PACKAGES = ("careamics", "torch", "lightning", "numpy", "bioimageio.core")
ACCELERATORS = ("auto", "gpu", "mps", "cpu")
"""Lightning accelerators offered in the forms and tools; ``auto`` picks CUDA, then Apple's MPS, then the CPU."""


@dataclass(frozen=True)
class EnvironmentInfo:
    """Package versions, the operating system and the device, for the reports and the provenance file."""

    versions: dict[str, str]
    system: str
    device: str


def package_version(name: str) -> str:
    """Return the installed version of *name*, or ``"not installed"``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _run(command: list[str]) -> str:
    """Return the standard output of *command*, or an empty string when it cannot run."""
    if shutil.which(command[0]) is None:
        return ""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def device_name() -> str:
    """Return the device PyTorch trains on: the CUDA GPU's name, ``Apple MPS`` or ``CPU``.

    Upstream searched the ``nvidia-smi`` table for the word "Tesla", which missed every other GPU.
    """
    import torch

    if torch.cuda.is_available():
        return f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "Apple MPS"
    return "CPU"


def collect() -> EnvironmentInfo:
    """Return the versions of the main packages, the operating system and the training device."""
    versions = {name: package_version(name) for name in REPORTED_PACKAGES}
    return EnvironmentInfo(versions, f"{platform.system()} {platform.machine()}", device_name())


def gpu_report() -> str:
    """Return section 2.1's answer: the device found, and the ``nvidia-smi`` table when there is one."""
    device = device_name()
    if device == "CPU":
        return "You do not have a GPU available: training will run on the CPU and take longer."
    table = _run(["nvidia-smi"])
    return f"You have GPU access: {device}" + (f"\n\n{table}" if table else "")


def accelerator(choice: str) -> str:
    """Return the Lightning accelerator for a form choice.

    Raises
    ------
    ValueError
        If the choice is not one of :data:`ACCELERATORS`, or the device asked for is not available.
    """
    if choice not in ACCELERATORS:
        raise ValueError(f"accelerator must be one of {', '.join(ACCELERATORS)}, not {choice!r}")
    device = device_name()
    if choice == "gpu" and not device.startswith("CUDA"):
        raise ValueError("no NVIDIA GPU is available: choose 'auto' or 'cpu'")
    if choice == "mps" and device != "Apple MPS":
        raise ValueError("Apple MPS is not available: choose 'auto' or 'cpu'")
    return choice
