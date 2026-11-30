"""Notebook section 5: choose the model, loss curves and quality control (cells 30, 32 and 34 of both notebooks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from labconstrictor_careamics import data, history, metrics, model, plotting, predict, qc, report
from labconstrictor_careamics.notebook.forms import Field, Form, heading, message, show_figure, show_table
from labconstrictor_careamics.notebook.session import Session

LOSS_PLOT = "lossCurvePlots.png"
QC_FIGURE = "QC_example_data.png"


def choose_qc_model(session: Session) -> Form:
    """Section 5: assess the model trained in this session, or another model folder (cell 30)."""

    def run(values: dict[str, Any]) -> None:
        folder = session.model_from_choice(values["Use_the_current_trained_model"], values["QC_model_folder"])
        session.qc_model_folder = folder
        message(f"The {folder.name} network will be evaluated")

    fields = [
        heading("Do you want to assess the model you just trained ?"),
        Field("Use_the_current_trained_model", True, "bool"),
        heading("If not, please provide the path to the model folder:"),
        Field("QC_model_folder", ""),
    ]
    return Form("Do you want to assess the model you just trained?", fields, run).show()


def _qc_model(session: Session) -> Path:
    """Return the model chosen in section 5 (a model folder of this app; a BMZ zip has no training history)."""
    if session.qc_model_folder is None:
        raise ValueError("run section 5 first (choose the model to evaluate)")
    if not session.qc_model_folder.is_dir():
        raise ValueError("quality control writes into a model folder: choose a model folder, not a .zip file")
    return session.qc_model_folder


def loss_curves(session: Session) -> Form:
    """Section 5.1: training and validation loss against epoch number (cell 32)."""

    def run(values: dict[str, Any]) -> None:
        _ = values
        folder = _qc_model(session)
        record = history.read_history(folder)
        show_figure(plotting.loss_curves(record, folder / history.QC_FOLDER / LOSS_PLOT))

    return Form("Show a plot of training errors vs. epoch number", [], run, "Plot", auto=True).show()


def quality_control(session: Session) -> Form:
    """Section 5.2: error maps and quality metrics against ground truth images (cell 34)."""

    def run(values: dict[str, Any]) -> None:
        folder = _qc_model(session)
        careamist = model.load(folder, "best")
        check_algorithm(careamist, session)
        source, target = session.path(values["Source_QC_folder"]), session.path(values["Target_QC_folder"])
        output = qc.qc_folder(folder)
        result = qc.run_qc(careamist, source, target, output, folder.name, predict.Hooks(progress=_print_progress))
        message(f"Quality control done on {len(result.rows)} image(s): {result.table}")
        show_table(result.rows)
        name = result.names[-1]
        truth, image = data.read_2d(target / name), data.read_2d(source / name)
        prediction = data.read_2d(output / qc.PREDICTION_FOLDER / name)
        figure = plotting.qc_example(
            (truth, image, prediction),
            metrics.compare(truth, image),
            metrics.compare(truth, prediction),
            output / QC_FIGURE,
        )
        show_figure(figure)
        loss_plot = output / LOSS_PLOT
        algorithm = model.algorithm(careamist)
        path = report.write_qc_report(algorithm, output, folder.name, result.rows, (loss_plot, output / QC_FIGURE))
        message(f"QC report: {path}")

    fields = [Field("Source_QC_folder", ""), Field("Target_QC_folder", "")]
    return Form("Choose the folders that contain your Quality Control dataset", fields, run).show()


def check_algorithm(careamist: object, session: Session) -> None:
    """Refuse a model of the other notebook's algorithm (a CARE model in the Noise2Void notebook, or the reverse).

    Raises
    ------
    ValueError
        If the model's algorithm is not the notebook's.
    """
    found = model.algorithm(careamist)  # type: ignore[arg-type]
    if found != session.algorithm:
        raise ValueError(f"this is a {found.upper()} model; this notebook runs {session.network} models")


def _print_progress(fraction: float | None, text: str) -> None:
    """Print a progress line (upstream printed "Running QC on: <file>" for each image)."""
    _ = fraction
    print(text)
