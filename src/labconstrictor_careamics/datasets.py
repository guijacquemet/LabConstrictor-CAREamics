"""The example datasets of section 3.1: the lab's ZeroCostDL4Mic datasets on Zenodo, or their shipped subsets.

New in this port (upstream linked the datasets from its wiki only). Downloads are checked by size and MD5 before they
are unpacked.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

APP_FOLDER = "LabConstrictor-CAREamics"


@dataclass(frozen=True)
class Dataset:
    """A Zenodo example dataset and the folders of its archive used by the notebook."""

    record: str
    archive: str
    size: int
    md5: str
    folder: str
    training_source: str
    training_target: str
    qc_source: str
    qc_target: str

    @property
    def url(self) -> str:
        """Return the download address of the archive."""
        return f"https://zenodo.org/records/{self.record}/files/{self.archive.replace(' ', '%20')}?download=1"


DATASETS = {
    "n2v": Dataset(
        "3713315",
        "Noise2Void (2D).zip",
        9173006,
        "e8130052e02cc073fb256a904dd90e71",
        "Noise2Void (2D)",
        "Training",
        "",
        "Test - Images",
        "",
    ),
    "care": Dataset(
        "3713330",
        "CARE (2D).zip",
        178823351,
        "76ad35678514d223747137f478eff6c4",
        "CARE (2D)",
        "Training - Low SNR images",
        "Training - High SNR images",
        "Test - Low SNR images",
        "Test - High SNR images",
    ),
}


def bundled_folder(dataset: Dataset) -> Path | None:
    """Return the shipped subset of *dataset*, or ``None`` when this installation has none.

    Installed app: ``<install folder>/LabConstrictor-CAREamics/example_data``; repository checkout: ``example_data``.
    """
    candidates = (
        Path(sys.prefix) / APP_FOLDER / "example_data" / dataset.folder,
        Path(__file__).resolve().parents[2] / "example_data" / dataset.folder,
    )
    return next((folder for folder in candidates if (folder / dataset.training_source).is_dir()), None)


def _md5(path: Path) -> str:
    """Return the MD5 of a file (Zenodo's published checksum)."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(dataset: Dataset, destination: Path, timeout: float = 600) -> Path:
    """Download, check and unpack *dataset* into *destination*; return ``destination/<dataset folder>``.

    Raises
    ------
    RuntimeError
        If the download fails or the file is not the published one (size or MD5).
    """
    import requests

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        archive = Path(scratch) / "dataset.zip"
        with requests.get(dataset.url, stream=True, timeout=timeout) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"the dataset could not be downloaded from {dataset.url} (HTTP {response.status_code})"
                )
            with archive.open("wb") as handle:
                for block in response.iter_content(1 << 20):
                    handle.write(block)
        if archive.stat().st_size != dataset.size or _md5(archive) != dataset.md5:
            raise RuntimeError(f"the file downloaded from {dataset.url} is not the published dataset: try again")
        with zipfile.ZipFile(archive) as unpacked:
            unpacked.extractall(destination)
    return destination / dataset.folder


def get_example_data(algorithm: str, destination: Path, full: bool = False) -> Path:
    """Put the example dataset of *algorithm* (``n2v`` or ``care``) in *destination* and return its folder.

    The small shipped subset is used unless *full* is asked or this installation has none.
    """
    dataset = DATASETS[algorithm]
    bundled = bundled_folder(dataset)
    if bundled is not None and not full:
        target = destination / dataset.folder
        shutil.copytree(bundled, target, dirs_exist_ok=True)
        return target
    return download(dataset, destination)
