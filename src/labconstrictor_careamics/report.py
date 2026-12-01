"""Training and quality-control PDF reports (cell 8 of both notebooks: ``pdf_export`` and ``qc_pdf_export``).

The text is upstream's, with CAREamics/PyTorch named where upstream named TensorFlow/csbdeep/n2v. Everything the
reports show is passed in (upstream read notebook globals). Differences: the version printed is the full version
(upstream printed ``v 1``), the device is named for any GPU (upstream only recognised "Tesla"), and the QC report is
written without the loss plot when section 5.1 was not run (Noise2Void 1.16.2 stopped with an error).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from labconstrictor_careamics import data
from labconstrictor_careamics.environment import EnvironmentInfo

if TYPE_CHECKING:
    from fpdf import FPDF

NETWORKS = {"n2v": "Noise2Void 2D", "care": "CARE 2D"}
LOSSES = {"n2v": "masked mean squared error (Noise2Void)", "care": "mean absolute error"}
ZEROCOST = (
    'ZeroCostDL4Mic: von Chamier, Lucas & Laine, Romain, et al. "Democratising deep learning for microscopy with '
    'ZeroCostDL4Mic." Nature Communications (2021).'
)
CAREAMICS = (
    "CAREamics: CAREamics contributors. CAREamics, https://github.com/CAREamics/careamics (documentation: "
    "https://careamics.github.io), 2024-2026."
)
REFERENCES = {
    "n2v": (
        ZEROCOST,
        'Noise2Void: Krull, Alexander, Tim-Oliver Buchholz, and Florian Jug. "Noise2void-learning denoising from '
        'single noisy images." Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2019.',
        CAREAMICS,
    ),
    "care": (
        ZEROCOST,
        'CARE: Weigert, Martin, et al. "Content-aware image restoration: pushing the limits of fluorescence '
        'microscopy." Nature methods 15.12 (2018): 1090-1097.',
        CAREAMICS,
    ),
}
REMINDER = (
    "Reminder: To estimate the quality of your model, please use the quality control section 5 of the notebook "
    "(error maps, SSIM, NRMSE and PSNR against ground truth images)."
)


@dataclass(frozen=True)
class TrainingReport:
    """What the training report shows; ``parameters`` are the table rows (name, value)."""

    algorithm: str
    model_folder: Path
    version: str
    parameters: tuple[tuple[str, object], ...]
    n_patches: int
    image_shape: tuple[int, ...]
    patch_size: int
    augmentation: str
    sources: tuple[tuple[str, Path], ...]
    pretrained: bool
    environment: EnvironmentInfo
    example_figure: Path | None = None
    seconds: float | None = None


def _pdf(header: str) -> FPDF:
    """Return a new A4 page with the bold header and today's date.

    The built-in PDF fonts know only Latin-1 (cp1252) characters; any other character (a path such as ``Łukasz`` or
    ``模型``) is written as ``?`` instead of stopping the report.
    """
    from fpdf import FPDF

    class _LenientPDF(FPDF):
        def normalize_text(self, text: str) -> str:
            if not self.is_ttf_font and self.core_fonts_encoding:
                return text.encode(self.core_fonts_encoding, "replace").decode("latin-1")
            return super().normalize_text(text)

    pdf = _LenientPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=11, style="B")
    pdf.multi_cell(180, 5, text=f"{header}\nDate: {datetime.date.today().isoformat()}", align="L")
    pdf.ln(1)
    return pdf


def _line(pdf: FPDF, label: str, value: str, width: int = 60) -> None:
    """Write a bold label followed by its value."""
    pdf.set_font("helvetica", size=10, style="B")
    pdf.cell(width, 5, text=label, align="L")
    pdf.set_font("helvetica", size=10)
    pdf.multi_cell(180 - width, 5, text=value, align="L")
    pdf.ln(1)


def _image(pdf: FPDF, path: Path | None, width: int = 170) -> None:
    """Insert a PNG *width* millimetres wide when it exists."""
    if path is None or not Path(path).is_file():
        return
    pdf.image(str(path), x=11, w=width)
    pdf.ln(2)


def _table(pdf: FPDF, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    """Write a small table of strings."""
    pdf.set_font("helvetica", size=8)
    with pdf.table(text_align="LEFT", line_height=4) as table:
        table.row([str(cell) for cell in header])
        for row in rows:
            table.row([f"{cell:.3f}" if isinstance(cell, float) else str(cell) for cell in row])
    pdf.ln(2)


def _references(pdf: FPDF, algorithm: str) -> None:
    """Write the references of *algorithm*."""
    pdf.set_font("helvetica", size=10, style="B")
    pdf.multi_cell(180, 5, text="References:", align="L")
    pdf.set_font("helvetica", size=9)
    for reference in REFERENCES[algorithm]:
        pdf.multi_cell(180, 5, text=f"- {reference}", align="L")


def _methods(report: TrainingReport) -> str:
    """Return the "materials and methods" paragraph."""
    network = NETWORKS[report.algorithm]
    origin = "retrained from a pretrained model" if report.pretrained else "trained from scratch"
    versions = report.environment.versions
    epochs = dict(report.parameters).get("number_of_epochs")
    return (
        f"The {network} model was {origin} for {epochs} epochs on {report.n_patches} image patches (image "
        f"dimensions: {report.image_shape}, patch size: ({report.patch_size},{report.patch_size})) with a batch size "
        f"of {dict(report.parameters).get('batch_size')} and a {LOSSES[report.algorithm]} loss function, using the "
        f"{network} notebook of LabConstrictor-CAREamics (v {report.version}), a port of ZeroCostDL4Mic (von Chamier "
        f"& Laine et al., 2021) to CAREamics. Key python packages used include careamics (v "
        f"{versions.get('careamics')}), torch (v {versions.get('torch')}) and numpy (v {versions.get('numpy')}). "
        f"The training ran on: {report.environment.device} ({report.environment.system})."
    )


def write_training_report(report: TrainingReport, model_name: str) -> Path:
    """Write ``<model>/<model_name>_training_report.pdf`` (upstream's ``pdf_export``)."""
    network = NETWORKS[report.algorithm]
    pdf = _pdf(f"Training report for {network} model ({model_name})")
    if report.seconds is not None:
        hours, rest = divmod(round(report.seconds), 3600)
        _line(pdf, "Training time:", f"{hours} hour(s) {rest // 60} min(s) {rest % 60} sec(s)", 35)
    else:
        _line(pdf, "Training time:", "the model has not been trained yet", 35)
    pdf.set_font("helvetica", size=10, style="B")
    pdf.multi_cell(180, 5, text="Information for your materials and method:", align="L")
    pdf.set_font("helvetica", size=10)
    pdf.multi_cell(180, 5, text=_methods(report), align="L")
    pdf.ln(1)
    _line(pdf, "Augmentation:", report.augmentation, 30)
    pdf.set_font("helvetica", size=10, style="B")
    pdf.multi_cell(180, 5, text="Parameters", align="L")
    _table(pdf, ("Parameter", "Value"), [(name, value) for name, value in report.parameters])
    for label, path in report.sources:
        _line(pdf, f"{label}:", str(path), 40)
    _line(pdf, "Model Path:", str(report.model_folder), 40)
    _image(pdf, report.example_figure, 120)
    _references(pdf, report.algorithm)
    pdf.ln(2)
    pdf.set_font("helvetica", size=9, style="I")
    pdf.multi_cell(180, 5, text=REMINDER, align="L")
    target = Path(report.model_folder) / f"{model_name}_training_report.pdf"
    return data.atomic_write(target, lambda temporary: pdf.output(str(temporary)))


def write_qc_report(
    algorithm: str, qc_folder: Path, model_name: str, rows: list[dict[str, object]], figures: tuple[Path, Path]
) -> Path:
    """Write ``<model>/Quality Control/<model_name>_QC_report.pdf`` (upstream's ``qc_pdf_export``).

    *figures* are the loss plot (section 5.1, may be missing) and the QC example figure (section 5.2).
    """
    pdf = _pdf(f"Quality Control report for {NETWORKS[algorithm]} model ({model_name})")
    loss_plot, example = figures
    pdf.set_font("helvetica", size=10, style="B")
    if Path(loss_plot).is_file():
        pdf.multi_cell(180, 5, text="Development of Training Losses", align="L")
        _image(pdf, loss_plot, 150)
    else:
        pdf.multi_cell(180, 5, text="No loss curve: run section 5.1 to add it to this report.", align="L")
    pdf.set_font("helvetica", size=10, style="B")
    pdf.multi_cell(180, 5, text="Quality Control Metrics", align="L")
    if rows:
        columns = tuple(rows[0])
        _table(pdf, columns, [tuple(row[column] for column in columns) for row in rows])
    pdf.add_page()
    pdf.set_font("helvetica", size=10, style="B")
    pdf.multi_cell(180, 5, text="Example Quality Control Visualisation", align="L")
    _image(pdf, example, 150)
    _references(pdf, algorithm)
    target = Path(qc_folder) / f"{model_name}_QC_report.pdf"
    return data.atomic_write(target, lambda temporary: pdf.output(str(temporary)))
