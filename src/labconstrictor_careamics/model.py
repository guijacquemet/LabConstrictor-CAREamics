"""Every call of CAREamics: configurations, model folders, loading and fine-tuning (cells 23 and 26).

Kept in one module (with :mod:`labconstrictor_careamics.train`) because the CAREamics API changes between minor
releases: an upgrade touches these two files. PyTorch and CAREamics are imported inside the functions, so importing
the package stays light.

A model is either a **model folder** written by this app (``weights_best.ckpt``, ``weights_last.ckpt`` — the names of
upstream's ``weights_best.h5`` / ``weights_last.h5`` — plus the training history and reports) or a **BioImage Model
Zoo zip** exported by CAREamics.
"""

from __future__ import annotations

import functools
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from labconstrictor_careamics import config, data

if TYPE_CHECKING:
    from careamics import CAREamist

WEIGHTS = {"best": "weights_best.ckpt", "last": "weights_last.ckpt"}
WEIGHTS_CHOICES = tuple(WEIGHTS)
CONFIG_FILE = "careamics.yaml"
ALGORITHMS = ("n2v", "care")


@dataclass(frozen=True)
class Network:
    """What a CAREamics configuration needs beyond the notebook's settings."""

    experiment_name: str
    patch_size: int
    batch_size: int
    epochs: int
    steps: int
    learning_rate: float
    seed: int
    accelerator: str = "auto"


def _trainer_params(network: Network) -> dict[str, Any]:
    """Return the Lightning trainer settings shared by both algorithms."""
    return {
        "max_epochs": network.epochs,
        "limit_train_batches": network.steps,
        "log_every_n_steps": 1,
        "accelerator": network.accelerator,
        "devices": 1,
        "enable_model_summary": False,
    }


def _common(network: Network, monitor_best: bool) -> dict[str, Any]:
    """Return the factory arguments shared by both algorithms (data on arrays, patches prepared by the package)."""
    checkpoints: dict[str, Any] = {"save_last": True, "auto_insert_metric_name": False}
    if monitor_best:
        checkpoints.update(monitor="val_loss", mode="min", save_top_k=1)
    return {
        "experiment_name": network.experiment_name,
        "data_type": "array",
        "axes": "SYX",
        "patch_size": [network.patch_size, network.patch_size],
        "batch_size": network.batch_size,
        "num_epochs": network.epochs,
        "augmentations": [],
        "num_workers": 0,
        "trainer_params": _trainer_params(network),
        "optimizer": "Adam",
        "optimizer_params": {"lr": network.learning_rate},
        "lr_scheduler": "ReduceLROnPlateau",
        "lr_scheduler_params": {"factor": config.LR_FACTOR, "patience": config.LR_PATIENCE},
        "checkpoint_params": checkpoints,
        "seed": network.seed,
    }


def n2v_configuration(network: Network, settings: config.N2VSettings) -> object:
    """Return the CAREamics Noise2Void configuration of Noise2Void 2D 1.16.2 (cell 26), with N2V2 / structN2V."""
    from careamics.config import create_advanced_n2v_config

    if settings.struct_n2v_axes not in config.STRUCT_N2V_AXES:
        raise ValueError(f"struct_n2v_axes must be one of {', '.join(config.STRUCT_N2V_AXES)}")
    return create_advanced_n2v_config(
        **_common(network, monitor_best=True),
        model_params={"depth": config.N2V_DEPTH, "num_channels_init": config.INITIAL_CHANNELS, "use_batch_norm": True},
        use_n2v2=settings.use_n2v2,
        roi_size=config.N2V_ROI_SIZE,
        masked_pixel_percentage=config.N2V_MASKED_PIXEL_PERCENTAGE,
        struct_n2v_axes=settings.struct_n2v_axes,
        struct_n2v_span=settings.struct_n2v_span,
        monitor_metric="val_loss",
    )


def care_configuration(network: Network) -> object:
    """Return the CAREamics CARE configuration of CARE 2D 1.15.3 (cell 26), without early stopping.

    ``early_stopping_params={}`` disables early stopping (``None`` would keep CAREamics' default, patience 3);
    1.15.3 trained for every epoch.
    """
    from careamics.config import create_advanced_care_config

    return create_advanced_care_config(
        **_common(network, monitor_best=True),
        model_params={"depth": config.CARE_DEPTH, "num_channels_init": config.INITIAL_CHANNELS},
        early_stopping_params={},
    )


def new_careamist(configuration: object, work_dir: Path, callbacks: list[object] | None = None) -> CAREamist:
    """Return a CAREamist that trains *configuration* in *work_dir* (no console progress bar: the app shows its own)."""
    from careamics import CAREamist

    quiet()
    return CAREamist(configuration, work_dir=work_dir, callbacks=callbacks, enable_progress_bar=False)  # type: ignore[arg-type]


def is_model_folder(path: Path) -> bool:
    """Return whether *path* is a model folder of this app (it holds a best or last weights file)."""
    return Path(path).is_dir() and any((Path(path) / name).is_file() for name in WEIGHTS.values())


def weights_file(path: Path, weights: str = "best") -> Path:
    """Return the checkpoint of a model folder for *weights* (``best`` or ``last``), or the BMZ zip itself.

    Raises
    ------
    ValueError
        If *weights* is not ``best`` or ``last``.
    FileNotFoundError
        If *path* is neither a model folder with that weights file nor a ``.zip`` file.
    """
    path = Path(path)
    if weights not in WEIGHTS:
        raise ValueError(f"Weights_choice must be 'best' or 'last', not {weights!r}")
    if path.is_file() and path.suffix.lower() == ".zip":
        return path
    candidate = path / WEIGHTS[weights]
    if candidate.is_file():
        return candidate
    if path.is_dir() and (path / "weights_best.h5").is_file():
        raise FileNotFoundError(
            f"{path} is a ZeroCostDL4Mic (TensorFlow) model: it cannot be loaded by CAREamics. Train a new model here."
        )
    raise FileNotFoundError(
        f"{path} is not a model of this app: expected a folder with {WEIGHTS[weights]} or a BioImage Model Zoo .zip"
    )


def load(path: Path, weights: str = "best") -> CAREamist:
    """Return the model at *path* (model folder or BMZ zip), ready to predict.

    Predictions use the weights loaded here, held in memory. CAREamics 0.3.5 would otherwise reload a checkpoint
    from disk at every call, and refuses to predict with a CARE model read from a BMZ zip (it asks for a "best"
    checkpoint that a zip does not have); ``tests/test_careamics.py`` checks this against CAREamics.
    """
    from careamics import CAREamist

    quiet()
    source = weights_file(path, weights)
    work_dir = scratch_folder()
    if source.suffix.lower() == ".zip":
        careamist = CAREamist(bmz_path=source, work_dir=work_dir, enable_progress_bar=False)
    else:
        careamist = CAREamist(checkpoint_path=source, work_dir=work_dir, enable_progress_bar=False)
    careamist._get_default_ckpt = lambda checkpoint: checkpoint  # type: ignore[method-assign]
    return careamist


@functools.lru_cache(maxsize=1)
def scratch_folder() -> Path:
    """Return the folder CAREamics may write prediction logs into: a new temporary folder for each process.

    A fixed shared folder failed for a second user of the same computer and mixed the logs of parallel runs.
    """
    return Path(tempfile.mkdtemp(prefix="labconstrictor_careamics_"))


def predict_array(careamist: CAREamist, plane: np.ndarray, tile: int, overlap: int) -> np.ndarray:
    """Return CAREamics' prediction of one 2D plane, always in tiles (CAREamics pads only tiled predictions).

    Whole-image prediction refuses sides that are not a multiple of 2**depth (37 × 41, 301 × 257...); upstream padded
    and cropped. Tiles larger than the plane are reduced by CAREamics.
    """
    predictions, _ = careamist.predict(
        np.ascontiguousarray(plane[None], np.float32),
        axes="SYX",
        data_type="array",
        tile_size=(tile, tile),
        tile_overlap=(overlap, overlap),
    )
    return np.asarray(predictions[0], np.float32).reshape(plane.shape)


def quiet() -> None:
    """Silence Lightning's start-up messages and CAREamics' information lines, which bury the notebook's own messages.

    CAREamics gives each module its own logger at INFO level with its own handler ("Creating prediction output
    directory",
    "Computed mean-std..."), so every ``careamics`` logger is set to WARNING (call after CAREamics is imported), and the
    statistics progress bar is turned off. Warnings and errors still show, except Lightning's data-loader advice.
    """
    import functools
    import importlib
    import logging
    import warnings

    for name in ("lightning.pytorch", "lightning.fabric", "lightning", "pytorch_lightning"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # CAREamics imports it only when training starts: import it now, so that its logger and progress bar are silenced.
    statistics = importlib.import_module("careamics.dataset.normalization.statistics")
    if not getattr(statistics.tqdm, "_quiet", False):
        statistics.tqdm = functools.partial(statistics.tqdm, disable=True)
        statistics.tqdm._quiet = True  # type: ignore[attr-defined]
    # CAREamics names some loggers after their module and others freely ("Statistics", "DataConfig"...); every one it
    # configured is in its LOGGERS table.
    registered = set(importlib.import_module("careamics.utils.logging").LOGGERS)
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if (name in registered or name.split(".")[0] == "careamics") and isinstance(logger, logging.Logger):
            logger.setLevel(logging.WARNING)
    # Lightning's advice for big datasets and an internal deprecation: the app loads data in the main process on
    # purpose (spawn-safe on Windows and macOS), so the notebook shows its own messages only.
    for message in (".*does not have many workers.*", ".*LeafSpec.*", ".*log_every_n_steps.*"):
        warnings.filterwarnings("ignore", message=message)


def algorithm(careamist: CAREamist) -> str:
    """Return ``n2v`` or ``care`` for a loaded model.

    Raises
    ------
    ValueError
        If the model was trained with another CAREamics algorithm.
    """
    name = str(careamist.config.algorithm_config.algorithm)
    if name not in ALGORITHMS:
        raise ValueError(f"this app runs Noise2Void and CARE models; this model is {name!r}")
    return name


def transfer_weights(careamist: CAREamist, pretrained: Path, weights: str) -> None:
    """Start *careamist* from the weights of a pretrained model (section 3.3), not from its training state.

    Loading a checkpoint for training would resume its epoch counter; only the network weights are copied.

    Raises
    ------
    ValueError
        If the pretrained network differs (algorithm, depth, N2V2): its weights do not fit.
    """
    source = load(pretrained, weights)
    if algorithm(source) != algorithm(careamist):
        raise ValueError(
            f"the pretrained model is a {algorithm(source)} model; this notebook trains {algorithm(careamist)}"
        )
    try:
        careamist.model.model.load_state_dict(source.model.model.state_dict())
    except RuntimeError as error:
        raise ValueError(f"the pretrained network differs from this one (depth or N2V2 option): {error}") from error


def save_configuration(careamist: CAREamist, model_folder: Path) -> Path:
    """Write the model's CAREamics configuration as ``careamics.yaml`` (CAREamics keeps it only in checkpoints)."""
    import yaml

    text = yaml.safe_dump(careamist.config.model_dump(mode="json", exclude_none=True), sort_keys=False)
    return data.atomic_write(Path(model_folder) / CONFIG_FILE, lambda temporary: temporary.write_text(text, "utf-8"))
