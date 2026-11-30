"""Notebook sections 1–3.1: dependencies, GPU, Google Drive and the example dataset (cells 8, 11 and 13)."""

from __future__ import annotations

from typing import Any

import labconstrictor_careamics
from labconstrictor_careamics import datasets, environment
from labconstrictor_careamics.notebook.forms import Field, Form, message
from labconstrictor_careamics.notebook.session import Session, on_colab


def load_dependencies(algorithm: str) -> Session:
    """Section 1.3: import PyTorch and CAREamics, report their versions, and return the notebook's session."""
    import importlib

    for name in ("torch", "careamics"):  # imported here so that a broken installation shows at section 1.3
        importlib.import_module(name)
    session = Session(algorithm)
    info = environment.collect()
    versions = ", ".join(f"{name} {version}" for name, version in info.versions.items())
    message(f"LabConstrictor-CAREamics {labconstrictor_careamics.__version__} ({session.network}): {versions}")
    message(f"Relative paths start from {session.base_folder}")
    message("Libraries installed")
    return session


def check_gpu() -> None:
    """Section 2.1: report the device training will use (CUDA GPU, Apple MPS or CPU)."""
    print(environment.gpu_report())


def mount_drive() -> None:
    """Section 2.2: mount Google Drive on Colab; locally, say that files are read from this computer."""
    if not on_colab():
        message("Running locally: your files are read from this computer, there is no Drive to mount.")
        return
    from google.colab import drive  # type: ignore[import-not-found]

    print("* Follow the instructions")
    print(
        '* Click on "Files" site on the right. Refresh the site. Your Google Drive folder should now be available '
        'here as "drive".'
    )
    drive.mount("/content/gdrive")


def download_example_data(session: Session) -> Form:
    """Section 3.1 (new): put the lab's example dataset in ``<base folder>/data`` (a small subset, or all of it)."""

    def run(values: dict[str, Any]) -> None:
        dataset = datasets.DATASETS[session.algorithm]
        folder = datasets.get_example_data(
            session.algorithm, session.base_folder / "data", values["download_full_dataset"]
        )
        message(f"Example dataset ready in {folder} (Zenodo, doi:10.5281/zenodo.{dataset.record}, CC-BY 4.0)")
        message(f"Training source: data/{dataset.folder}/{dataset.training_source}")
        if dataset.training_target:
            message(f"Training target: data/{dataset.folder}/{dataset.training_target}")
        message(f"Test images: data/{dataset.folder}/{dataset.qc_source}")

    fields = [Field("download_full_dataset", False, "bool", help="Download the whole dataset from Zenodo")]
    return Form("Download the example dataset (optional)", fields, run).show()
