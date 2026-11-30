"""Predict with a trained model: single images and stacks (section 6.1, cell 37 of both notebooks).

Stacks are predicted plane by plane, as upstream. Large planes are predicted in tiles (256 × 256, 48 pixels of
overlap) so that memory stays bounded; small planes in one piece. Outputs are float32 ImageJ TIFFs with the input's
file name in the results folder.

Differences from upstream: the data folder is read without its sub-folders (upstream walked them but wrote every
result into one folder, so equal names overwrote each other); only TIFF files are read; a stack found while
``Data_type`` is ``Single_Images`` (or the reverse) is refused with a message instead of failing later.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from labconstrictor_careamics import data

if TYPE_CHECKING:
    from careamics import CAREamist

TILE = 256
OVERLAP = 48
TILE_ABOVE = 512
"""Planes with a side longer than this are predicted in tiles."""
DATA_TYPES = ("Single_Images", "Stacks")


@dataclass
class Hooks:
    """Optional ``progress(fraction, message)`` and ``check_cancel()`` callbacks (LabConstrictor-Tools' hooks)."""

    progress: Callable[[float | None, str], None] | None = None
    check_cancel: Callable[[], None] | None = None

    def report(self, fraction: float | None, message: str) -> None:
        """Report progress and stop when cancelled."""
        if self.check_cancel is not None:
            self.check_cancel()
        if self.progress is not None:
            self.progress(fraction, message)


def predict_plane(careamist: CAREamist, plane: np.ndarray) -> np.ndarray:
    """Return the prediction of one 2D plane (float32, the intensity scale of the training data)."""
    tiled = max(plane.shape) > TILE_ABOVE
    predictions, _ = careamist.predict(
        np.ascontiguousarray(plane[None], np.float32),
        axes="SYX",
        data_type="array",
        tile_size=(TILE, TILE) if tiled else None,
        tile_overlap=(OVERLAP, OVERLAP),
    )
    return np.asarray(predictions[0], np.float32).reshape(plane.shape)


def predict_image(careamist: CAREamist, image: np.ndarray, hooks: Hooks | None = None) -> np.ndarray:
    """Return the prediction of a 2D image or of every plane of a stack.

    Raises
    ------
    ValueError
        If the image is neither 2D nor a stack of 2D planes.
    """
    hooks = hooks or Hooks()
    if image.ndim == 2:
        return predict_plane(careamist, image)
    if image.ndim != 3:
        raise ValueError(f"expected a 2D image or a stack, got shape {image.shape}")
    planes = []
    for index in range(image.shape[0]):
        hooks.report(index / image.shape[0], f"plane {index + 1}/{image.shape[0]}")
        planes.append(predict_plane(careamist, image[index]))
    return np.stack(planes)


def check_data_type(image: np.ndarray, data_type: str, name: str) -> None:
    """Refuse an image that does not match the ``Data_type`` chosen in section 6.1.

    Raises
    ------
    ValueError
        If the choice is unknown or the image is a stack while single images were chosen (or the reverse).
    """
    if data_type not in DATA_TYPES:
        raise ValueError(f"Data_type must be one of {', '.join(DATA_TYPES)}")
    if data_type == "Single_Images" and image.ndim != 2:
        raise ValueError(f"{name} is a stack of shape {image.shape}: choose Data_type 'Stacks'")
    if data_type == "Stacks" and image.ndim != 3:
        raise ValueError(f"{name} is a single 2D image: choose Data_type 'Single_Images'")


def predict_folder(
    careamist: CAREamist, data_folder: Path, result_folder: Path, data_type: str, hooks: Hooks | None = None
) -> list[Path]:
    """Predict every TIFF of *data_folder* into *result_folder* (same file names) and return the written files."""
    hooks = hooks or Hooks()
    data.check_separate_folders(data_folder, result_folder)
    files = data.image_files(data_folder, "data")
    written = []
    for index, path in enumerate(files):
        hooks.report(index / len(files), f"Predicting {path.name} ({index + 1}/{len(files)})")
        image = data.read_image(path)
        check_data_type(image, data_type, path.name)
        written.append(data.write_tiff(Path(result_folder) / path.name, predict_image(careamist, image, hooks)))
    hooks.report(1.0, f"{len(written)} prediction(s) saved in {result_folder}")
    return written
