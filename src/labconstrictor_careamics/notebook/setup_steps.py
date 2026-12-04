"""Notebook sections 1–3.1: dependencies, base folder, GPU, Google Drive, example dataset (cells 8, 11 and 13)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import labconstrictor_careamics
from labconstrictor_careamics import datasets, environment
from labconstrictor_careamics.notebook.forms import Field, Form, message
from labconstrictor_careamics.notebook.session import Session, on_colab, remember_base_folder

TRITON_NOTICE = "triton not found"
"""Start of the line the CUDA builds of PyTorch log at import when Triton is missing (always on Windows). It only
concerns PyTorch's flop counter, which nothing here uses, but it shows in red and reads as an error."""


class _NoTritonNotice(logging.Filter):
    """Drop PyTorch's import-time Triton notice (:data:`TRITON_NOTICE`); every other record passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith(TRITON_NOTICE)


def hide_triton_notice() -> None:
    """Keep PyTorch's harmless Triton notice out of the notebook.

    The filter sits on the logger that emits the notice, so no other logger is touched.
    """
    logger = logging.getLogger("torch.utils.flop_counter")
    if not any(isinstance(f, _NoTritonNotice) for f in logger.filters):
        logger.addFilter(_NoTritonNotice())


def load_dependencies(algorithm: str) -> Session:
    """Section 1.3: import PyTorch and CAREamics, report their versions, and return the notebook's session."""
    import importlib

    hide_triton_notice()  # before the first import of torch: the notice is logged while torch is imported
    for name in ("torch", "careamics"):  # imported here so that a broken installation shows at section 1.3
        importlib.import_module(name)
    session = Session(algorithm)
    info = environment.collect()
    versions = ", ".join(f"{name} {version}" for name, version in info.versions.items())
    message(f"LabConstrictor-CAREamics {labconstrictor_careamics.__version__} ({session.network}): {versions}")
    message("Libraries installed")
    choose_base_folder(session)
    return session


def choose_base_folder(session: Session) -> Form:
    """Section 1.3 (new): the folder that relative paths start from (example data, models, results).

    It is remembered for the next notebook. Uninstalling the app keeps it: it holds your data.
    """

    def run(values: dict[str, Any]) -> None:
        text = str(values["base_folder"]).strip()
        if not text:
            raise ValueError("the base folder is empty: type a folder, for example ~/LabConstrictor-CAREamics")
        folder = Path(text).expanduser()
        if not folder.is_absolute():
            raise ValueError(f"type a full path for the base folder (for example {Path.home() / text})")
        folder.mkdir(parents=True, exist_ok=True)
        session.base_folder = folder
        if not on_colab():
            remember_base_folder(folder)
        message(f"Relative paths start from {folder}")

    fields = [
        Field(
            "base_folder",
            str(session.base_folder),
            help="Example data, models and results with a relative path go here. Kept when the app is uninstalled.",
        )
    ]
    return Form("Where your files go", fields, run, button_label="Use this folder", auto=True).show()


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
