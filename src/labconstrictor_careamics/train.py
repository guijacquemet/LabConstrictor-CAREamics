"""Prepare the patches and train a Noise2Void or CARE model with CAREamics (sections 4.1 and 4.2, cells 26 and 28).

The patches are made by :mod:`labconstrictor_careamics.patches` as upstream makes them, then CAREamics trains on the
arrays (axes ``SYX``, no further augmentation, explicit validation patches). After training the model folder gets
``weights_best.ckpt`` and ``weights_last.ckpt``, ``careamics.yaml``, ``Quality Control/training_evaluation.csv`` and a
BioImage Model Zoo zip.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from labconstrictor_careamics import augment, config, data, history, model, patches

if TYPE_CHECKING:
    from careamics import CAREamist

DEFAULT_SEED = 42
BMZ_SUFFIX = "_BMZ.zip"
MIN_BMZ_NAME = 5


@dataclass(frozen=True)
class TrainingData:
    """The patches of a training run and what the report says about them."""

    algorithm: str
    split: patches.PatchSplit
    patch_size: int
    steps: int
    n_images: int
    image_shape: tuple[int, ...]
    notes: tuple[str, ...] = ()


@dataclass
class Hooks:
    """Optional training callbacks.

    ``on_epoch(epoch, logs)`` runs after each epoch, ``on_batch(done, total)`` after each batch, and ``check_cancel()``
    before and after each batch (it raises to stop, as LabConstrictor-Tools' ``check_cancel``).
    """

    on_epoch: Callable[[int, dict[str, float]], None] | None = None
    on_batch: Callable[[int, int], None] | None = None
    check_cancel: Callable[[], None] | None = None


@dataclass
class TrainingResult:
    """What training produced."""

    history: history.History
    seconds: float
    model_folder: Path
    careamist: Any = field(repr=False, default=None)


def prepare_n2v(
    source: Path, settings: config.N2VSettings, augmentation: bool, seed: int = DEFAULT_SEED
) -> TrainingData:
    """Return the Noise2Void patches of the images in *source* (2D images or stacks), as 1.16.2's cell 26."""
    images = [data.read_image(path).astype(np.float32) for path in data.image_files(source, "training source")]
    smallest = min(min(image.shape[-2:]) for image in images)
    decision = config.decide_patch_size(settings.patch_size, (smallest, smallest))
    split = patches.n2v_patches(images, decision.patch_size, augmentation, settings.percentage_validation, seed)
    steps = config.steps_per_epoch(len(split.x_train), settings.batch_size, settings.number_of_steps)
    return TrainingData("n2v", split, decision.patch_size, steps, len(images), images[0].shape, decision.notes)


def read_pairs(source: Path, target: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the training image pairs of two folders (matched by name, as float32).

    Raises
    ------
    ValueError
        If a source and its target differ in shape.
    """
    pairs = []
    for source_file, target_file in data.image_pairs(source, target):
        pair = (data.read_image(source_file).astype(np.float32), data.read_image(target_file).astype(np.float32))
        if pair[0].shape != pair[1].shape:
            raise ValueError(f"{source_file.name}: source {pair[0].shape} and target {pair[1].shape} differ in shape")
        pairs.append(pair)
    return pairs


def prepare_care(
    source: Path,
    target: Path,
    settings: config.CARESettings,
    augmentation: config.CAREAugmentation,
    seed: int = DEFAULT_SEED,
    save_to: Path | None = None,
) -> TrainingData:
    """Return the CARE patch pairs of two folders, augmented first when asked (1.15.3's cells 21 and 26).

    With *save_to*, the augmented pairs are also written to ``Training_source_augmented`` and
    ``Training_target_augmented`` in that folder (1.15.3's ``Save_augmented_images``).
    """
    pairs = read_pairs(source, target)
    if augmentation.use_data_augmentation:
        planes = [
            (s, t)
            for source_image, target_image in pairs
            for s, t in zip(patches.planes(source_image), patches.planes(target_image), strict=True)
        ]
        pairs = augment.augment_dataset(planes, augmentation, seed)
        if save_to is not None:
            save_augmented(pairs, Path(save_to))
    smallest = min(min(pair[0].shape[-2:]) for pair in pairs)
    decision = config.decide_patch_size(settings.patch_size, (smallest, smallest))
    split = patches.care_patches(
        pairs, decision.patch_size, settings.number_of_patches, settings.percentage_validation, seed
    )
    steps = config.steps_per_epoch(len(split.x_train), settings.batch_size, settings.number_of_steps)
    return TrainingData("care", split, decision.patch_size, steps, len(pairs), pairs[0][0].shape, decision.notes)


def save_augmented(pairs: list[tuple[np.ndarray, np.ndarray]], folder: Path) -> None:
    """Write augmented pairs to ``Training_source_augmented`` / ``Training_target_augmented`` in *folder*.

    Files of an earlier, larger run (``augmented_*.tif``) are removed first, so the folders hold this run only.
    """
    for name in ("Training_source_augmented", "Training_target_augmented"):
        for stale in (folder / name).glob("augmented_*.tif"):
            stale.unlink()
    for index, (source, target) in enumerate(pairs):
        data.write_tiff(folder / "Training_source_augmented" / f"augmented_{index:04d}.tif", source)
        data.write_tiff(folder / "Training_target_augmented" / f"augmented_{index:04d}.tif", target)


def check_model_folder(model_folder: Path, inputs: list[Path | None]) -> None:
    """Refuse a model folder that is, contains or lies inside an input folder (training data, pretrained model).

    Replacing such a folder (``overwrite``) would delete the training data.

    Raises
    ------
    ValueError
        If the model folder overlaps one of *inputs*.
    """
    for folder in inputs:
        if folder is not None:
            try:
                data.check_separate_folders(folder, model_folder)
            except ValueError:
                raise ValueError(
                    f"the model folder {model_folder} overlaps {folder}: replacing it would delete your data. "
                    "Choose another model_path or model_name."
                ) from None


def _callback(hooks: Hooks) -> object:
    """Return a Lightning callback calling *hooks* (built here so that importing this module needs no Lightning).

    The callback keeps *hooks* as its ``hooks`` attribute, so a later step can change what it reports to.
    """
    from lightning.pytorch import Callback

    class _Progress(Callback):
        def __init__(self) -> None:
            self.hooks = hooks

        def on_train_batch_start(self, trainer: object, module: object, batch: object, index: int) -> None:
            if self.hooks.check_cancel is not None:
                self.hooks.check_cancel()

        def on_train_batch_end(
            self, trainer: object, module: object, outputs: object, batch: object, index: int
        ) -> None:
            if self.hooks.on_batch is not None:
                self.hooks.on_batch(index + 1, int(trainer.num_training_batches))  # type: ignore[attr-defined]
            if self.hooks.check_cancel is not None:
                self.hooks.check_cancel()

        def on_train_epoch_end(self, trainer: object, module: object) -> None:
            if self.hooks.on_epoch is not None:
                metrics = trainer.callback_metrics.items()  # type: ignore[attr-defined]
                self.hooks.on_epoch(int(trainer.current_epoch), {key: float(value) for key, value in metrics})  # type: ignore[attr-defined]

    return _Progress()


def _ordered(training: TrainingData, batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the training patches in the order giving ``steps`` batches per epoch (repeated when needed)."""
    split = training.split
    order = patches.step_order(len(split.x_train), batch_size, training.steps, seed)
    targets = None if split.y_train is None else split.y_train[order]
    return split.x_train[order], targets


def build(
    training: TrainingData, model_folder: Path, network: model.Network, settings: object, hooks: Hooks
) -> CAREamist:
    """Return the CAREamist that will train in *model_folder* (sections 4.1)."""
    if training.algorithm == "n2v":
        configuration = model.n2v_configuration(network, settings)  # type: ignore[arg-type]
    else:
        configuration = model.care_configuration(network)
    return model.new_careamist(configuration, model_folder, [_callback(hooks)])


def train(
    careamist: CAREamist, training: TrainingData, model_folder: Path, batch_size: int, seed: int
) -> TrainingResult:
    """Train, then write the weights, configuration and training history into *model_folder* (section 4.2)."""
    x_train, y_train = _ordered(training, batch_size, seed)
    split = training.split
    start = time.monotonic()
    careamist.train(train_data=x_train, train_data_target=y_train, val_data=split.x_val, val_data_target=split.y_val)
    seconds = time.monotonic() - start
    record = losses(careamist)
    finish_model_folder(careamist, model_folder)
    history.write_history(model_folder, record)
    return TrainingResult(record, seconds, Path(model_folder), careamist)


def losses(careamist: CAREamist) -> history.History:
    """Return the per-epoch losses and learning rate CAREamics logged (one row per completed epoch)."""
    report = careamist.get_losses()

    def by_epoch(series: object) -> dict[int, float]:
        return {int(epoch): float(value) for epoch, value in zip(series.epoch, series.value, strict=True)}

    train_loss, val_loss, rate = by_epoch(report.train_loss), by_epoch(report.val_loss), by_epoch(report.learning_rate)
    epochs = sorted(train_loss)
    nan = float("nan")
    return history.History(
        [train_loss[e] for e in epochs], [val_loss.get(e, nan) for e in epochs], [rate.get(e, nan) for e in epochs]
    )


def finish_model_folder(careamist: CAREamist, model_folder: Path) -> None:
    """Copy the best and last checkpoints to ``weights_best.ckpt`` / ``weights_last.ckpt``; write ``careamics.yaml``.

    Raises
    ------
    RuntimeError
        If CAREamics saved no checkpoint (training stopped before the end of the first epoch).
    """
    callback = careamist.trainer.checkpoint_callback
    last = Path(callback.last_model_path) if callback and callback.last_model_path else None
    best = Path(callback.best_model_path) if callback and callback.best_model_path else last
    if last is None or not last.is_file():
        raise RuntimeError("training stopped before the first epoch ended: no weights were saved")
    best = best if best and best.is_file() else last
    data.atomic_write(Path(model_folder) / model.WEIGHTS["best"], lambda temporary: shutil.copy2(best, temporary))
    data.atomic_write(Path(model_folder) / model.WEIGHTS["last"], lambda temporary: shutil.copy2(last, temporary))
    model.save_configuration(careamist, model_folder)


def save_partial(careamist: CAREamist, model_folder: Path) -> bool:
    """After an interruption: keep the weights and the training history saved so far; return whether any were."""
    try:
        finish_model_folder(careamist, model_folder)
        history.write_history(model_folder, losses(careamist))
    except (RuntimeError, OSError, KeyError, ValueError):
        return False
    return True


def export_bmz(
    careamist: CAREamist, model_folder: Path, model_name: str, example: np.ndarray, description: str
) -> Path:
    """Write ``<model>/<model_name>_BMZ.zip`` (BioImage Model Zoo format; N2V upstream exported one for Fiji)."""
    import re

    size = example.shape[-1] // 8 * 8
    sample = np.ascontiguousarray(example[None, :size, :size], np.float32)
    friendly = re.sub(r"[^A-Za-z0-9_()-]", "_", model_name)
    if len(friendly) < MIN_BMZ_NAME:  # the BioImage Model Zoo needs names of at least 5 characters
        friendly = f"{friendly}_model"
    path = Path(model_folder) / f"{model_name}{BMZ_SUFFIX}"
    careamist.export_to_bmz(
        path_to_archive=path,
        friendly_model_name=friendly,
        input_array=sample,
        authors=[{"name": "LabConstrictor-CAREamics user"}],
        general_description=description,
        data_description="Images used to train this model with the LabConstrictor-CAREamics notebooks.",
    )
    return path


def elapsed(seconds: float) -> tuple[int, int, int]:
    """Return *seconds* as hours, minutes and seconds (the notebooks' "Time elapsed")."""
    hours, rest = divmod(round(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return hours, minutes, secs
