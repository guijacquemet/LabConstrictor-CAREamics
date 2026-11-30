"""Quality control of a trained model against ground truth (section 5.2, cell 34 of both notebooks).

For every source image of the QC folder (and its ground truth of the same name in the target folder): predict into
``<model>/Quality Control/Prediction/<name>``; compare source and prediction with the ground truth
(:mod:`labconstrictor_careamics.metrics`); save the SSIM and root squared error maps as
``Quality Control/{SSIM,RSE}_GTvs{Prediction,Source}_<name>``; write ``Quality Control/QC_metrics_<model>.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from labconstrictor_careamics import data, history, metrics, predict

if TYPE_CHECKING:
    from careamics import CAREamist

PREDICTION_FOLDER = "Prediction"
MAP_PREFIXES = ("SSIM_GTvsPrediction_", "SSIM_GTvsSource_", "RSE_GTvsPrediction_", "RSE_GTvsSource_")


@dataclass(frozen=True)
class QCResult:
    """The QC table, where it was written, and the folders of the images it compared."""

    rows: list[dict[str, object]]
    table: Path
    qc_folder: Path
    names: list[str]


def qc_folder(model_folder: Path) -> Path:
    """Return ``<model>/Quality Control``."""
    return Path(model_folder) / history.QC_FOLDER


def table_path(model_folder: Path, model_name: str) -> Path:
    """Return ``<model>/Quality Control/QC_metrics_<model_name>.csv``."""
    return qc_folder(model_folder) / f"QC_metrics_{model_name}.csv"


def run_qc(
    careamist: CAREamist,
    source_folder: Path,
    target_folder: Path,
    output_folder: Path,
    model_name: str,
    hooks: predict.Hooks | None = None,
) -> QCResult:
    """Run section 5.2 on 2D image pairs; outputs go to *output_folder* (the model's ``Quality Control`` folder)."""
    hooks = hooks or predict.Hooks()
    pairs = data.image_pairs(source_folder, target_folder, "quality control")
    output_folder = Path(output_folder)
    rows = []
    for index, (source_file, target_file) in enumerate(pairs):
        name = source_file.name
        hooks.report(index / len(pairs), f"Running QC on: {name}")
        source, truth = data.read_2d(source_file), data.read_2d(target_file)
        if source.shape != truth.shape:
            raise ValueError(f"{name}: source {source.shape} and ground truth {truth.shape} differ in shape")
        prediction = predict.predict_plane(careamist, source)
        data.write_tiff(output_folder / PREDICTION_FOLDER / name, prediction)
        by_prediction, by_source = metrics.compare(truth, prediction), metrics.compare(truth, source)
        maps = (by_prediction.ssim_map, by_source.ssim_map, by_prediction.rse_map, by_source.rse_map)
        for prefix, image in zip(MAP_PREFIXES, maps, strict=True):
            data.write_tiff(output_folder / f"{prefix}{name}", image)
        rows.append(metrics.qc_row(name, by_prediction, by_source))
    table = data.write_table(output_folder / f"QC_metrics_{model_name}.csv", metrics.QC_COLUMNS, rows)
    hooks.report(1.0, f"QC metrics saved in {table}")
    return QCResult(rows, table, output_folder, [pair[0].name for pair in pairs])
