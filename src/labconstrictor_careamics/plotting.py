"""Figures of the notebooks (cells 18, 26, 32, 34 and 39 of both). Every function returns a figure; saving is optional.

UI layer: drawing only. Images are shown as upstream (``simple_norm(percent=99)``): contrast from the 0.5 and 99.5
percentiles, magma colour map for the training preview, gray elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from labconstrictor_careamics import data
from labconstrictor_careamics.history import History

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from labconstrictor_careamics.metrics import Comparison


def _figure(size: tuple[float, float]) -> Figure:
    """Return a new figure that is not attached to pyplot (so nothing is shown unless the caller displays it)."""
    from matplotlib.figure import Figure

    return Figure(figsize=size)


def save(figure: Figure, path: Path | None) -> Figure:
    """Save *figure* as a PNG to *path* when one is given (tight bounding box, atomically)."""
    if path is not None:
        data.atomic_write(path, lambda temporary: figure.savefig(temporary, bbox_inches="tight", format="png"))
    return figure


def show(axis: Axes, image: np.ndarray, title: str = "", cmap: str = "gray") -> None:
    """Draw a 2D image with 99 % contrast and *title*, without axes."""
    low, high = np.percentile(image, (0.5, 99.5))
    axis.imshow(image, cmap=cmap, vmin=low, vmax=high if high > low else low + 1, interpolation="nearest")
    axis.set_title(title, fontsize=13)
    axis.axis("off")


def training_example(source: np.ndarray, target: np.ndarray | None = None, path: Path | None = None) -> Figure:
    """Return section 3.1's preview: a training image (N2V), or a source and its target (CARE)."""
    if target is None:
        figure = _figure((8, 8))
        show(figure.add_subplot(1, 1, 1), first_plane(source), "Training source", cmap="magma")
        return save(figure, path)
    figure = _figure((16, 8))
    show(figure.add_subplot(1, 2, 1), first_plane(source), "Training source", cmap="magma")
    show(figure.add_subplot(1, 2, 2), first_plane(target), "Training target", cmap="magma")
    return save(figure, path)


def first_plane(image: np.ndarray) -> np.ndarray:
    """Return a 2D image itself, or the middle plane of a stack."""
    return image if image.ndim == 2 else image[image.shape[0] // 2]


def patch_examples(x: np.ndarray, y: np.ndarray | None, title: str, count: int = 5) -> Figure:
    """Return a row of training patches (N2V), or of source/target patch pairs (CARE, two rows) (section 4.1)."""
    count = min(count, len(x))
    rows = 1 if y is None else 2
    figure = _figure((3 * count, 3 * rows + 0.5))
    figure.suptitle(title, fontsize=14)
    for index in range(count):
        show(figure.add_subplot(rows, count, index + 1), x[index], "source" if y is not None else f"patch {index + 1}")
        if y is not None:
            show(figure.add_subplot(rows, count, count + index + 1), y[index], "target")
    return figure


def loss_curves(record: History, path: Path | None = None) -> Figure:
    """Return section 5.1's plot: training and validation loss, linear and log scale (``lossCurvePlots.png``)."""
    figure = _figure((15, 10))
    epochs = np.arange(1, len(record.loss) + 1)
    for row, scale in enumerate(("linear", "log")):
        axis = figure.add_subplot(2, 1, row + 1)
        axis.plot(epochs, record.loss, label="Training loss")
        axis.plot(epochs, record.val_loss, label="Validation loss")
        axis.set_yscale(scale)
        title = "Training loss and validation loss vs. epoch number"
        axis.set_title(title + (" (log scale)" if scale == "log" else " (linear scale)"))
        axis.set_ylabel("Loss")
        axis.set_xlabel("Epoch number")
        axis.legend()
    return save(figure, path)


def qc_example(
    images: tuple[np.ndarray, np.ndarray, np.ndarray],
    by_source: Comparison,
    by_prediction: Comparison,
    path: Path | None = None,
) -> Figure:
    """Return section 5.2's figure for one image: target, source, prediction, then SSIM and RSE maps of each."""
    figure = _figure((15, 15))
    for index, (image, title) in enumerate(zip(images, ("Target", "Source", "Prediction"), strict=True)):
        show(figure.add_subplot(3, 3, index + 1), image, title)
    maps = (
        (5, by_source.ssim_map, "Target vs. Source", f"mSSIM: {by_source.mssim:.3f}", "CMRmap", (0, 1)),
        (6, by_prediction.ssim_map, "Target vs. Prediction", f"mSSIM: {by_prediction.mssim:.3f}", "CMRmap", (0, 1)),
        (
            8,
            by_source.rse_map,
            "Target vs. Source",
            f"NRMSE: {by_source.nrmse:.3f}, PSNR: {by_source.psnr:.3f}",
            "Greys",
            (0, 1),
        ),
        (
            9,
            by_prediction.rse_map,
            "Target vs. Prediction",
            f"NRMSE: {by_prediction.nrmse:.3f}, PSNR: {by_prediction.psnr:.3f}",
            "Greys",
            (0, 1),
        ),
    )
    for position, image, title, label, cmap, (low, high) in maps:
        axis = figure.add_subplot(3, 3, position)
        drawn = axis.imshow(image, cmap=cmap, vmin=low, vmax=high)
        figure.colorbar(drawn, ax=axis, fraction=0.046, pad=0.04)
        axis.set_title(title, fontsize=13)
        axis.set_xlabel(label, fontsize=12)
        axis.set_xticks([])
        axis.set_yticks([])
        if position in (5, 8):
            axis.set_ylabel("SSIM maps" if position == 5 else "RSE maps", fontsize=14)
    return save(figure, path)


def prediction_pair(source: np.ndarray, prediction: np.ndarray, plane: int = 0) -> Figure:
    """Return section 6.2's side-by-side view of an input and its prediction (a plane of a stack)."""
    if source.ndim == 3:
        source, prediction = source[plane], prediction[plane]
    figure = _figure((16, 8))
    show(figure.add_subplot(1, 2, 1), source, "Input")
    show(figure.add_subplot(1, 2, 2), prediction, "Predicted output")
    return figure
