"""Training from Fiji and napari: *Train Noise2Void* and *Train CARE* (sections 3–4 of the notebooks).

The tools use the notebooks' default advanced parameters (batch size, validation percentage, learning rate) and data
augmentation; the model folder is the notebooks' (weights, history, ``careamics.yaml``, BMZ zip, provenance). Progress
is reported after every batch (at most once a second) and every epoch; Cancel stops within a batch and keeps what was
saved: the best and last weights so far and the loss table, with the provenance file saying where training stopped.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from labconstrictor_careamics import config, data, environment, model, provenance, train
from labconstrictor_careamics.bridge import tool_error, tool_hooks

if TYPE_CHECKING:
    from careamics import CAREamist

TRAINING_STEP = "train"


@dataclass(frozen=True)
class TrainingRequest:
    """What a training tool's form gives: data, where the model goes, and the settings the tool exposes."""

    algorithm: str
    sources: Path
    targets: Path | None
    parent_folder: Path
    model_name: str
    settings: config.N2VSettings | config.CARESettings
    overwrite: bool = False
    augmentation: bool | config.CAREAugmentation = True
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def model_folder(self) -> Path:
        """Return the new model's folder."""
        return Path(self.parent_folder) / self.model_name.strip()


def check_request(request: TrainingRequest) -> None:
    """Refuse a request that cannot train, with what to do.

    Raises
    ------
    ToolError
        If the model name is empty, the parent folder is missing, or the model exists and overwrite is off.
    """
    name = request.model_name.strip()
    if not name or any(character in name for character in '/\\:*?"<>|'):
        raise tool_error("invalid_parameter", 'give the model a name without / \\ : * ? " < > |')
    if not Path(request.parent_folder).is_dir():
        raise tool_error("invalid_parameter", f"the model folder {request.parent_folder} does not exist")
    try:
        train.check_model_folder(request.model_folder, [request.sources, request.targets])
    except ValueError as problem:
        raise tool_error("invalid_parameter", str(problem)) from None
    if request.model_folder.exists() and not request.overwrite:
        raise tool_error("invalid_parameter", f"{request.model_folder} exists: tick 'overwrite' or choose another name")


class _Progress:
    """Reports batches (at most once a second, 0–0.9 of the bar) and epochs to the host; stops on Cancel."""

    def __init__(self, epochs: int, folder: Path, record: dict[str, object]) -> None:
        from labconstrictor_tools import check_cancel, progress

        self.epochs, self.folder, self.record = epochs, folder, record
        self.progress, self.check_cancel = progress, check_cancel
        self.epoch, self.last = 0, 0.0

    def batch_done(self, done: int, total: int) -> None:
        """Report the fraction of training done, at most once a second."""
        now = time.monotonic()
        if now - self.last >= 1.0:
            self.last = now
            fraction = 0.9 * (self.epoch + done / max(total, 1)) / self.epochs
            self.progress(fraction, f"Epoch {self.epoch + 1}/{self.epochs}: batch {done}/{total}")

    def epoch_done(self, epoch: int, logs: dict[str, float]) -> None:
        """Report the epoch's losses."""
        self.epoch = epoch + 1
        loss, val_loss = logs.get("train_loss_epoch", logs.get("train_loss", 0.0)), logs.get("val_loss", 0.0)
        self.progress(
            0.9 * self.epoch / self.epochs,
            f"Epoch {self.epoch}/{self.epochs}: loss {loss:.4f}, val_loss {val_loss:.4f}",
        )

    def hooks(self) -> train.Hooks:
        """Return the training hooks."""
        return train.Hooks(on_epoch=self.epoch_done, on_batch=self.batch_done, check_cancel=self.check_cancel)


def _prepare(request: TrainingRequest) -> train.TrainingData:
    """Return the training patches of *request*."""
    try:
        if request.algorithm == "n2v":
            return train.prepare_n2v(request.sources, request.settings, bool(request.augmentation))  # type: ignore[arg-type]
        return train.prepare_care(request.sources, request.targets, request.settings, request.augmentation)  # type: ignore[arg-type]
    except (ValueError, FileNotFoundError) as problem:
        raise tool_error("invalid_parameter", str(problem)) from None


def _keep_partial(careamist: CAREamist, folder: Path, record: dict[str, object], epochs: int) -> None:
    """After a Cancel: keep the weights and loss table saved so far, and say where training stopped."""
    kept = train.save_partial(careamist, folder)
    record["stopped"] = "cancelled" if kept else "cancelled before the first epoch ended: no weights were saved"
    record["epochs_requested"] = epochs
    provenance.write_run_file(folder, TRAINING_STEP, record, [], environment.collect())


def train_model(request: TrainingRequest) -> tuple[list[dict[str, object]], str, train.TrainingResult]:
    """Train a model as sections 3–4 of the notebooks; return the loss table, a summary and the training result."""
    from labconstrictor_tools import Cancelled

    check_request(request)
    training = _prepare(request)
    folder = request.model_folder
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    settings = request.settings
    record: dict[str, object] = {
        "algorithm": request.algorithm,
        "settings": settings,
        "sources": request.sources,
        "targets": request.targets,
        "stopped": "running",
        **request.extra,
    }
    inputs = data.image_files(request.sources, "training source")
    provenance.write_run_file(folder, TRAINING_STEP, record, inputs, environment.collect())
    reporter = _Progress(settings.number_of_epochs, folder, record)
    network = model.Network(
        request.model_name.strip(),
        training.patch_size,
        settings.batch_size,
        settings.number_of_epochs,
        training.steps,
        settings.initial_learning_rate,
        train.DEFAULT_SEED,
    )
    careamist = train.build(training, folder, network, settings, reporter.hooks())
    try:
        result = train.train(careamist, training, folder, settings.batch_size, train.DEFAULT_SEED)
    except Cancelled:
        _keep_partial(careamist, folder, record, settings.number_of_epochs)
        raise
    tool_hooks().report(0.95, "Exporting the BioImage Model Zoo zip")
    description = f"{'Noise2Void' if request.algorithm == 'n2v' else 'CARE'} 2D model trained from Fiji or napari."
    zip_path = train.export_bmz(careamist, folder, request.model_name.strip(), training.split.x_val[0], description)
    record["stopped"] = "finished"
    provenance.write_run_file(folder, TRAINING_STEP, record, inputs, environment.collect())
    rows = [
        {"epoch": index + 1, "loss": loss, "val_loss": val, "learning rate": rate}
        for index, (loss, val, rate) in enumerate(
            zip(result.history.loss, result.history.val_loss, result.history.learning_rate, strict=True)
        )
    ]
    hours, minutes, seconds = train.elapsed(result.seconds)
    summary = (
        f"Model saved in {folder} after {len(rows)} epoch(s) ({hours} h {minutes} min {seconds} s); "
        f"final validation loss {rows[-1]['val_loss']:.4f}. BioImage Model Zoo zip: {zip_path.name}."
    )
    return rows, summary, result


def n2v_request_from_image(
    image: np.ndarray, parent_folder: Path, model_name: str, settings: config.N2VSettings, overwrite: bool
) -> tuple[TrainingRequest, Path]:
    """Return a Noise2Void request training on the image open in the host, written to a temporary folder.

    Raises
    ------
    ToolError
        If the image is not 2D or a stack of 2D planes.
    """
    if image.ndim not in (2, 3):
        raise tool_error("wrong_dimensions", f"choose a single-channel 2D image or stack; got shape {image.shape}")
    scratch = Path(tempfile.mkdtemp(prefix="careamics_n2v_image_"))
    data.write_tiff(scratch / "image.tif", np.asarray(image, np.float32))
    request = TrainingRequest(
        "n2v",
        scratch,
        None,
        parent_folder,
        model_name,
        settings,
        overwrite,
        extra={"trained_on": "the image open in the host"},
    )
    return request, scratch


def with_defaults(settings: config.N2VSettings | config.CARESettings) -> config.N2VSettings | config.CARESettings:
    """Return *settings* with the notebooks' default advanced parameters (the tools do not expose them)."""
    if isinstance(settings, config.N2VSettings):
        return config.n2v_with_defaults(replace(settings, use_default_advanced_parameters=True))
    return config.care_with_defaults(replace(settings, use_default_advanced_parameters=True))


def _folder(value: object, role: str) -> Path:
    """Return a folder input of a tool as a path; refuse an unset one."""
    if value is None or not str(value).strip():
        raise tool_error("invalid_parameter", f"choose the {role}")
    return Path(str(value))


def train_noise2void(
    image: np.ndarray | None,
    training_folder: object,
    model_folder: object,
    model_name: str,
    number_of_epochs: int,
    patch_size: int,
    use_n2v2: bool,
    overwrite: bool,
) -> tuple[list[dict[str, object]], np.ndarray | None, str]:
    """*Train Noise2Void*: on the open image (then also return it denoised) or on a folder of images."""
    settings = with_defaults(
        config.N2VSettings(number_of_epochs=number_of_epochs, patch_size=patch_size, use_n2v2=use_n2v2)
    )
    parent = _folder(model_folder, "model folder")
    if image is None:
        request = TrainingRequest(
            "n2v", _folder(training_folder, "training image or folder"), None, parent, model_name, settings, overwrite
        )
        rows, summary, _ = train_model(request)
        return rows, None, summary
    return _train_on_array(np.asarray(image), parent, model_name, settings, overwrite)


def _train_on_array(
    image: np.ndarray, parent: Path, model_name: str, settings: config.N2VSettings, overwrite: bool
) -> tuple[list[dict[str, object]], np.ndarray, str]:
    """Train Noise2Void on an image or stack open in the host; return the loss table, it denoised, and a summary."""
    request, scratch = n2v_request_from_image(image, parent, model_name, settings, overwrite)
    try:
        rows, summary, result = train_model(request)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    from labconstrictor_careamics import predict

    denoised = predict.predict_image(
        model.load(result.model_folder, "last"), np.asarray(image, np.float32), tool_hooks()
    )
    return rows, denoised, summary


def train_noise2void_stack(
    stack: np.ndarray,
    model_folder: object,
    model_name: str,
    number_of_epochs: int,
    patch_size: int,
    use_n2v2: bool,
    overwrite: bool,
) -> tuple[list[dict[str, object]], object, str]:
    """*Train Noise2Void on a stack*: train on every plane of the open stack and return the stack denoised (TYX)."""
    from labconstrictor_tools import WithAxes

    if np.asarray(stack).ndim != 3:
        raise tool_error("wrong_dimensions", f"choose a single-channel stack (planes, Y, X); got shape {stack.shape}")
    settings = with_defaults(
        config.N2VSettings(number_of_epochs=number_of_epochs, patch_size=patch_size, use_n2v2=use_n2v2)
    )
    rows, denoised, summary = _train_on_array(
        np.asarray(stack), _folder(model_folder, "model folder"), model_name, settings, overwrite
    )
    return rows, WithAxes(denoised, "TYX"), summary


def train_care_on_images(
    source: np.ndarray,
    target: np.ndarray,
    model_folder: object,
    model_name: str,
    number_of_epochs: int,
    patch_size: int,
    number_of_patches: int,
    overwrite: bool,
) -> tuple[list[dict[str, object]], np.ndarray, str]:
    """*Train CARE on two open images*: a low-quality image and its high-quality version; return the source restored.

    Raises
    ------
    ToolError
        If the two images are not 2D images of the same shape.
    """
    source, target = np.asarray(source, np.float32), np.asarray(target, np.float32)
    if source.ndim != 2 or source.shape != target.shape:
        raise tool_error(
            "wrong_dimensions", f"choose two 2D images of the same size; got {source.shape} and {target.shape}"
        )
    settings = with_defaults(
        config.CARESettings(
            number_of_epochs=number_of_epochs, patch_size=patch_size, number_of_patches=number_of_patches
        )
    )
    scratch = Path(tempfile.mkdtemp(prefix="careamics_care_images_"))
    data.write_tiff(scratch / "source" / "image.tif", source)
    data.write_tiff(scratch / "target" / "image.tif", target)
    request = TrainingRequest(
        "care",
        scratch / "source",
        scratch / "target",
        _folder(model_folder, "model folder"),
        model_name,
        settings,
        overwrite,
        config.CAREAugmentation(),
        extra={"trained_on": "two images open in the host"},
    )
    try:
        rows, summary, result = train_model(request)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    from labconstrictor_careamics import predict

    restored = predict.predict_plane(model.load(result.model_folder, "best"), source)
    return rows, restored, summary


def train_care(
    training_source: object,
    training_target: object,
    model_folder: object,
    model_name: str,
    number_of_epochs: int,
    patch_size: int,
    number_of_patches: int,
    overwrite: bool,
) -> tuple[list[dict[str, object]], str]:
    """*Train CARE* on two folders of paired images."""
    settings = with_defaults(
        config.CARESettings(
            number_of_epochs=number_of_epochs, patch_size=patch_size, number_of_patches=number_of_patches
        )
    )
    request = TrainingRequest(
        "care",
        _folder(training_source, "training source folder"),
        _folder(training_target, "training target folder"),
        _folder(model_folder, "model folder"),
        model_name,
        settings,
        overwrite,
        config.CAREAugmentation(),
    )
    rows, summary, _ = train_model(request)
    return rows, summary
