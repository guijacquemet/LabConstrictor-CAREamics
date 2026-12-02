"""What the notebook's steps share (upstream kept it in notebook globals: ``model_name``, ``model``, ``X``...)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labconstrictor_careamics import config, model

NETWORKS = {"n2v": "Noise2Void 2D", "care": "CARE 2D"}


def on_colab() -> bool:
    """Return whether the notebook runs on Google Colab."""
    return "google.colab" in sys.modules


def remembered_base_folder_file() -> Path:
    """Return the file that keeps the base folder chosen in section 1.3 for the next notebook (local only)."""
    import os

    home = Path(os.environ.get("LC_HOME") or Path.home() / ".labconstrictor")
    return home / "state" / "LabConstrictor-CAREamics_notebook_base_folder.txt"


def default_base_folder() -> Path:
    """Return where relative paths start.

    ``/content`` on Colab; locally the folder chosen last in section 1.3, else ``~/LabConstrictor-CAREamics``.
    """
    if on_colab():
        return Path("/content")
    try:
        remembered = remembered_base_folder_file().read_text(encoding="utf-8").strip()
    except OSError:
        remembered = ""
    if remembered and Path(remembered).is_absolute():
        return Path(remembered)
    return Path.home() / "LabConstrictor-CAREamics"


def remember_base_folder(folder: Path) -> None:
    """Keep *folder* as the base folder of the next notebook (best effort: a read-only home only loses the default)."""
    target = remembered_base_folder_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(folder) + "\n", encoding="utf-8")
    except OSError:
        pass


@dataclass
class Session:
    """State passed from one notebook step to the next; *algorithm* is ``n2v`` or ``care``."""

    algorithm: str
    base_folder: Path = field(default_factory=default_base_folder)
    training_source: Path | None = None
    training_target: Path | None = None
    model_folder: Path | None = None
    settings: Any = None
    accelerator: str = "auto"
    augmentation: Any = None
    pretrained: Path | None = None
    pretrained_weights: str = "best"
    pretrained_learning_rate: float | None = None
    training: Any = None
    careamist: Any = None
    training_seconds: float | None = None
    qc_model_folder: Path | None = None
    example_figure: Path | None = None
    last_prediction_folder: tuple[Path, Path] | None = None
    augmented_folder: Path | None = None
    trained: bool = False

    def __post_init__(self) -> None:
        if self.algorithm not in NETWORKS:
            raise ValueError(f"algorithm must be one of {', '.join(NETWORKS)}")
        if self.settings is None:
            self.settings = config.N2VSettings() if self.algorithm == "n2v" else config.CARESettings()
        if self.augmentation is None:
            self.augmentation = True if self.algorithm == "n2v" else config.CAREAugmentation()

    @property
    def network(self) -> str:
        """Return the network's name as the notebook writes it (``Noise2Void 2D`` or ``CARE 2D``)."""
        return NETWORKS[self.algorithm]

    @property
    def model_name(self) -> str:
        """Return the name of the model folder of this session.

        Raises
        ------
        ValueError
            If section 3.1 was not run.
        """
        if self.model_folder is None:
            raise ValueError("run section 3.1 first")
        return self.model_folder.name

    def path(self, text: str) -> Path:
        """Return *text* as a path; a relative path starts from :attr:`base_folder`.

        Raises
        ------
        ValueError
            If *text* is empty.
        """
        if not str(text).strip():
            raise ValueError("a folder or file path is empty: fill it in above")
        path = Path(str(text).strip()).expanduser()
        return path if path.is_absolute() else self.base_folder / path

    def model_from_choice(self, use_current: bool, folder_text: str) -> Path:
        """Return the model: the one trained in this session, or the folder (or BMZ zip) typed in (sections 5, 6).

        Raises
        ------
        ValueError
            If the current model is asked for but none was trained in this session.
        FileNotFoundError
            If the path is not a model of this app.
        """
        if use_current:
            if not self.trained or self.model_folder is None or not model.is_model_folder(self.model_folder):
                raise ValueError("no model was trained in this session: untick the box and give a model folder")
            return self.model_folder
        folder = self.path(folder_text)
        model.weights_file(
            folder, "last" if folder.is_dir() and not (folder / model.WEIGHTS["best"]).is_file() else "best"
        )
        return folder
