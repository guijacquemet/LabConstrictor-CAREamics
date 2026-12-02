"""The training history table ``Quality Control/training_evaluation.csv`` (cells 23, 28 and 32 of both notebooks).

Columns ``loss``, ``val_loss`` and ``learning rate``, one row per epoch, as upstream (users' scripts read them).
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from labconstrictor_careamics.data import move_into_place

QC_FOLDER = "Quality Control"
HISTORY_FILE = "training_evaluation.csv"
COLUMNS = ("loss", "val_loss", "learning rate")


@dataclass(frozen=True)
class History:
    """Per-epoch training loss, validation loss and learning rate."""

    loss: list[float]
    val_loss: list[float]
    learning_rate: list[float]

    def __post_init__(self) -> None:
        if not len(self.loss) == len(self.val_loss) == len(self.learning_rate):
            raise ValueError("loss, val_loss and learning rate must have one value per epoch")


def history_path(model_folder: Path) -> Path:
    """Return ``<model>/Quality Control/training_evaluation.csv``."""
    return Path(model_folder) / QC_FOLDER / HISTORY_FILE


def write_history(model_folder: Path, history: History) -> Path:
    """Write the training history table of a model folder, atomically."""
    path = history_path(model_folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".training_evaluation.", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(zip(history.loss, history.val_loss, history.learning_rate, strict=True))
    move_into_place(temporary, path)
    return path


def read_history(model_folder: Path) -> History:
    """Return the training history of a model folder.

    Raises
    ------
    FileNotFoundError
        If the model folder has no training history (it was not trained by this app or ZeroCostDL4Mic).
    """
    path = history_path(model_folder)
    if not path.is_file():
        raise FileNotFoundError(f"no training history in {model_folder}: {QC_FOLDER}/{HISTORY_FILE} is missing")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rate = "learning rate" if rows and "learning rate" in rows[0] else "lr"
    return History(
        [float(row["loss"]) for row in rows],
        [float(row["val_loss"]) for row in rows],
        [float(row[rate]) if row.get(rate) not in (None, "") else float("nan") for row in rows],
    )


def recovered_learning_rate(model_folder: Path, weights: str, default: float) -> tuple[float, str]:
    """Return the learning rate to continue from a pretrained model (section 3.3, cell 23) and where it came from.

    ``last``: the last epoch's rate; ``best``: the rate at the lowest validation loss. Without a history, *default*.
    """
    try:
        history = read_history(model_folder)
    except FileNotFoundError:
        return default, "no training history: the initial learning rate is used"
    if not history.loss:
        return default, "empty training history: the initial learning rate is used"
    index = (
        len(history.loss) - 1
        if weights == "last"
        else min(range(len(history.val_loss)), key=history.val_loss.__getitem__)
    )
    rate = history.learning_rate[index]
    if math.isnan(rate):  # the table has no learning rate column
        return default, "the training history has no learning rate: the initial learning rate is used"
    return rate, f"{weights} learning rate"
