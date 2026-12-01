"""What the Fiji and napari tools call (``labconstrictor_careamics_lc_tools``, LabConstrictor-Tools bridge).

``labconstrictor_tools`` is imported only inside the functions: the package must work without it (Colab, the
notebooks, the command line). Loaded models are cached by their file's state, so a host that keeps its worker (napari)
does not reload PyTorch and the weights at every run.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from labconstrictor_careamics import data, environment, model, predict, provenance, qc

if TYPE_CHECKING:
    from careamics import CAREamist
    from labconstrictor_tools.diagnostics import Check

MODEL_SOURCES = ("Model folder", "BioImage Model Zoo zip")


@dataclass(frozen=True)
class ModelChoice:
    """The model a tool's form names: a model folder of this app, or a BMZ zip, and which weights of a folder."""

    source: str
    folder: Path | None = None
    zip_file: Path | None = None
    weights: str = "best"

    def path(self) -> Path:
        """Return the model's path.

        Raises
        ------
        ValueError
            If the source is unknown or its path was not given.
        """
        if self.source not in MODEL_SOURCES:
            raise ValueError(f"the model must be one of: {', '.join(MODEL_SOURCES)}")
        path = self.folder if self.source == MODEL_SOURCES[0] else self.zip_file
        if path is None or not str(path).strip():
            raise ValueError(f"choose the {self.source.lower()} of your model")
        return Path(path)


def tool_error(code: str, text: str) -> Exception:
    """Return a LabConstrictor-Tools ``ToolError`` (shown to the person as a plain message)."""
    from labconstrictor_tools import ToolError

    return ToolError(code, text)


def tool_hooks() -> predict.Hooks:
    """Return hooks that report progress to the host and stop when the person cancels."""
    from labconstrictor_tools import check_cancel, progress

    return predict.Hooks(progress=progress, check_cancel=check_cancel)


@functools.lru_cache(maxsize=2)
def _cached(path: str, weights: str, state: tuple[int, int]) -> CAREamist:
    """Load a model once per (path, weights, size and modification time of its weights file)."""
    _ = state
    return model.load(Path(path), weights)


def load(choice: ModelChoice) -> CAREamist:
    """Return the model of *choice*, loaded once; refuse a missing or wrong model with what to do."""
    try:
        source = model.weights_file(choice.path(), choice.weights)
        careamist = _cached(str(choice.path()), choice.weights, (source.stat().st_size, source.stat().st_mtime_ns))
        model.algorithm(careamist)
    except (ValueError, FileNotFoundError) as problem:
        raise tool_error("invalid_parameter", str(problem)) from None
    return careamist


def restore(image: np.ndarray, choice: ModelChoice) -> tuple[np.ndarray, str]:
    """Return the restored image (float32) and a summary: what Fiji and napari show after *Denoise image*."""
    if image.ndim != 2:
        raise tool_error(
            "wrong_dimensions", f"choose a single-channel 2D image (or one plane); got shape {image.shape}"
        )
    careamist = load(choice)
    hooks = tool_hooks()
    hooks.report(None, "Predicting")
    restored = predict.predict_plane(careamist, np.asarray(image, np.float32), hooks)
    name = model.algorithm(careamist).upper()
    return (
        restored,
        f"Restored with the {name} model {choice.path().name} ({image.shape[1]} x {image.shape[0]} pixels).",
    )


def restore_stack(stack: np.ndarray, choice: ModelChoice) -> tuple[object, str]:
    """Return a restored time-lapse or Z-stack (plane by plane, cancellable between planes) and a summary.

    The result keeps the stack's axes (``TYX``), so Fiji opens it as a hyperstack like the input.
    """
    from labconstrictor_tools import WithAxes

    if stack.ndim != 3:
        raise tool_error("wrong_dimensions", f"choose a single-channel stack (planes, Y, X); got shape {stack.shape}")
    careamist = load(choice)
    restored = predict.predict_image(careamist, np.asarray(stack, np.float32), tool_hooks())
    name = model.algorithm(careamist).upper()
    summary = f"Restored {stack.shape[0]} plane(s) with the {name} model {choice.path().name}."
    return WithAxes(restored, "TYX"), summary


def restore_folder(data_folder: Path, result_folder: Path, choice: ModelChoice) -> tuple[list[dict[str, object]], str]:
    """Run section 6.1 of the notebooks on a folder (2D images and stacks); return a table of files and a summary."""
    data_folder, result_folder = Path(data_folder), Path(result_folder)
    try:
        files = data.image_files(data_folder, "data")
        data.check_separate_folders(data_folder, result_folder)
    except (ValueError, FileNotFoundError) as problem:
        raise tool_error("invalid_parameter", str(problem)) from None
    careamist = load(choice)
    hooks = tool_hooks()
    rows = []
    for index, path in enumerate(files):
        hooks.report(index / len(files), f"{path.name} ({index + 1}/{len(files)})")
        try:
            image = data.read_image(path)
        except ValueError as problem:
            raise tool_error("wrong_dimensions", str(problem)) from None
        written = data.write_tiff(result_folder / path.name, predict.predict_image(careamist, image))
        rows.append({"file": path.name, "shape": "x".join(str(n) for n in image.shape), "output": str(written)})
    settings = {"model": choice.path(), "weights": choice.weights, "data_folder": data_folder}
    provenance.write_run_file(result_folder, "predict", settings, files, environment.collect())
    return rows, f"{len(rows)} image(s) restored into {result_folder}."


def quality_control(choice: ModelChoice, sources: Path, targets: Path) -> tuple[list[dict[str, object]], str]:
    """Run section 5.2 of the notebooks for a model folder; return the QC table and a summary.

    The outputs (predictions, maps, ``QC_metrics_<model>.csv``) go into the model's ``Quality Control`` folder, as in
    the notebooks; a BMZ zip has no such folder, so its QC outputs go next to the zip, in ``<zip name>_QC``.
    """
    careamist = load(choice)
    path = choice.path()
    output = qc.qc_folder(path) if path.is_dir() else path.with_name(f"{path.stem}_QC")
    name = path.name if path.is_dir() else path.stem
    try:
        result = qc.run_qc(careamist, Path(sources), Path(targets), output, name, tool_hooks())
    except (ValueError, FileNotFoundError) as problem:
        raise tool_error("invalid_parameter", str(problem)) from None
    inputs = [pair[0] for pair in data.image_pairs(Path(sources), Path(targets), "quality control")]
    settings = {"model": path, "weights": choice.weights, "sources": sources, "targets": targets}
    provenance.write_run_file(output, "quality_control", settings, inputs, environment.collect())
    mean = float(np.mean([row["Prediction v. GT mSSIM"] for row in result.rows]))
    return result.rows, f"QC of {len(result.rows)} image(s): mean prediction mSSIM {mean:.3f}. Table: {result.table}"


def torch_checks() -> list[Check]:
    """Return a diagnostics line for PyTorch: its version and the device training would use."""
    import torch
    from labconstrictor_tools.diagnostics import Check

    device = environment.device_name()
    detail = f"PyTorch {torch.__version__}, CAREamics {environment.package_version('careamics')}, device: {device}"
    if device != "CPU":
        return [Check("gpu libraries", "PyTorch", "ok", detail)]
    fix = "Prediction is fine on the CPU; train long models on an NVIDIA GPU, Apple Silicon or Colab."
    return [Check("gpu libraries", "PyTorch", "info", detail, fix)]
