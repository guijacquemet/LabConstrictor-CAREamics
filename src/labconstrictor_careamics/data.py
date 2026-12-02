"""Find, read and write the images of a run (cells 18, 26, 34 and 37 of both notebooks).

Differences from upstream: only TIFF files (``.tif``/``.tiff``) are read, in sorted order (upstream listed every file
of a folder in ``os.listdir`` order, so any other file stopped quality control and the "last" QC image was arbitrary);
source and target images are paired by name and every image needs its partner; outputs are written atomically.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

TIFF_SUFFIXES = (".tif", ".tiff")


def _read_umask_once() -> int:
    """Return the umask at import, when no other thread of this package writes files yet."""
    umask = os.umask(0)
    os.umask(umask)
    return umask


_UMASK_AT_IMPORT = _read_umask_once()


def _existing_folder(folder: Path, role: str) -> Path:
    """Return *folder* when it is an existing folder; refuse empty or missing paths with a clear message."""
    if not str(folder).strip() or str(folder) == ".":
        raise ValueError(f"no {role} folder was given")
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"the {role} folder does not exist: {folder}")
    return Path(folder)


def image_files(folder: Path, role: str = "image") -> list[Path]:
    """Return the TIFF files of *folder* (not its sub-folders), sorted by name.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist or holds no TIFF file.
    """
    files = sorted(
        path
        for path in _existing_folder(folder, role).iterdir()
        if path.is_file() and path.suffix.lower() in TIFF_SUFFIXES and not path.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"no .tif file in the {role} folder {folder}")
    return files


def image_pairs(sources: Path, targets: Path, role: str = "training") -> list[tuple[Path, Path]]:
    """Return ``(source, target)`` file pairs matched by name.

    Raises
    ------
    ValueError
        If the two folders do not hold the same file names.
    """
    source_files = {path.name: path for path in image_files(sources, f"{role} source")}
    target_files = {path.name: path for path in image_files(targets, f"{role} target")}
    if source_files.keys() != target_files.keys():
        only_sources = sorted(source_files.keys() - target_files.keys())
        only_targets = sorted(target_files.keys() - source_files.keys())
        raise ValueError(
            "source and target images must have the same file names; "
            f"without a target: {only_sources or 'none'}; without a source: {only_targets or 'none'}"
        )
    return [(source_files[name], target_files[name]) for name in sorted(source_files)]


def read_image(path: Path) -> np.ndarray:
    """Return the pixels of a TIFF file, with singleton axes removed.

    Raises
    ------
    ValueError
        If the image is RGB or has more than three axes (the notebooks work on single-channel 2D images or stacks).
    """
    import tifffile

    image = np.squeeze(tifffile.imread(path))
    if image.ndim == 3 and image.shape[-1] in (3, 4) and image.shape[0] > 4:
        raise ValueError(f"{Path(path).name} looks like an RGB image; use single-channel (grayscale) images")
    if image.ndim not in (2, 3):
        raise ValueError(f"{Path(path).name} has shape {image.shape}: expected a 2D image or a stack of 2D images")
    return image


def read_2d(path: Path) -> np.ndarray:
    """Return a 2D image.

    Raises
    ------
    ValueError
        If the file holds a stack.
    """
    image = read_image(path)
    if image.ndim != 2:
        raise ValueError(f"{Path(path).name} is a stack of shape {image.shape}; this step needs 2D images")
    return image


def write_tiff(path: Path, image: np.ndarray) -> Path:
    """Write *image* as an ImageJ-compatible float32 TIFF, atomically (a partly written file never appears)."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tif", dir=path.parent)
    os.close(handle)
    try:
        axes = "YX" if image.ndim == 2 else "ZYX"
        tifffile.imwrite(temporary, image.astype(np.float32), imagej=True, metadata={"axes": axes})
        move_into_place(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


def check_separate_folders(inputs: Path, results: Path) -> None:
    """Refuse a results folder that is, contains or lies inside the input folder (symbolic links resolved).

    Outputs are named after the inputs, so a shared folder would replace the original images.

    Raises
    ------
    ValueError
        If the two folders overlap.
    """
    source, target = Path(inputs).resolve(), Path(results).resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError(
            f"the results folder {results} overlaps the image folder {inputs}: the outputs would replace or mix with "
            "your original images. Choose a new, separate results folder."
        )


def write_table(path: Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> Path:
    """Write *rows* as a CSV table with *columns*, atomically."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".csv", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    move_into_place(temporary, path)
    return path


def move_into_place(temporary: str | Path, path: Path) -> None:
    """Give *temporary* the mode a newly created file gets (``0o666`` minus the umask), then move it to *path*.

    ``tempfile.mkstemp`` creates files readable by their owner only (``0o600``); without this, every result would stay
    unreadable to the rest of a group sharing the folder.
    """
    os.chmod(temporary, 0o666 & ~_umask())
    os.replace(temporary, path)


def _umask() -> int:
    """Return the process umask without changing it (Linux), else the one read when this module was imported.

    Reading it with ``os.umask`` means setting it for a moment, and a file another thread creates in that moment gets
    the wrong mode; the import-time value is the fallback where ``/proc`` does not exist (macOS, Windows).
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("Umask:"):
                return int(line.split()[1], 8)
    except OSError:
        pass
    return _UMASK_AT_IMPORT


def atomic_write(path: Path, write: Callable[[Path], object]) -> Path:
    """Call ``write(temporary)`` and move the temporary file to *path* (a partly written file never appears)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    try:
        write(Path(temporary))
        move_into_place(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path
