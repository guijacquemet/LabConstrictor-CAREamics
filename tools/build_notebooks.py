"""Build the two notebooks from the vendored ZeroCostDL4Mic notebooks (Noise2Void 2D 1.16.2, CARE 2D 1.15.3).

Every markdown cell is copied unchanged except the edits of :data:`TEXT_CHANGES` (each must occur exactly once);
notes for the app follow the cells they concern (:data:`NOTES`); every code cell becomes a one-line call of the step
in :mod:`labconstrictor_careamics.notebook`, under the title of the original cell. A version cell (LabConstrictor
template) comes first, and a new cell offers the example dataset in section 3.1. Run after changing a step's call
or a note: ``python tools/build_notebooks.py``; ``tests/test_notebooks.py`` checks the files are current.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.0.3"
REPOSITORY = "guijacquemet/LabConstrictor-CAREamics"
COLAB_PACKAGES = ("careamics==0.3.5", "pydantic==2.13.5", "fpdf2==2.8.8")
"""Installed on Colab besides the app's package; torch comes from Colab when it suits CAREamics (see install_cell)."""
TORCH_FALLBACK = ("torch==2.11.0", "torchvision==0.26.0")
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"


@dataclass(frozen=True)
class Notebook:
    """One notebook to build: its reference, its output, and the algorithm its steps run."""

    algorithm: str
    reference: str
    name: str
    folder: str
    network: str
    text_changes: dict[int, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)

    @property
    def path(self) -> Path:
        """Return the generated notebook's path."""
        return ROOT / "notebooks" / self.folder / f"{self.name}.ipynb"


STEPS = {
    8: "from labconstrictor_careamics import notebook\n\nsession = notebook.load_dependencies({algorithm!r})",
    11: "notebook.check_gpu()",
    13: "notebook.mount_drive()",
    18: "notebook.training_parameters(session)",
    21: "notebook.data_augmentation(session)",
    23: "notebook.pretrained_weights(session)",
    26: "notebook.prepare_training(session)",
    28: "notebook.start_training(session)",
    30: "notebook.choose_qc_model(session)",
    32: "notebook.loss_curves(session)",
    34: "notebook.quality_control(session)",
    37: "notebook.predictions(session)",
    39: "notebook.inspect_predictions(session)",
}
"""Original code cell index -> its replacement (the install cell 5 is written by :func:`install_cell`). Each call
ends with ';' so that Jupyter does not print the returned form under the cell."""
EXAMPLE_CELL_BEFORE = 18
"""The new example-dataset cell goes just before the section 3.1 parameters cell."""
TITLES = {
    13: "Play the cell to connect your Google Drive to Colab",
    18: "Setting main training parameters",
    21: "Data augmentation",
    30: "Choose the model to evaluate",
    37: "Generate prediction(s) from unseen dataset",
    39: "Run this cell to display a randomly chosen input and its corresponding predicted output.",
}
"""Cell titles where upstream's first heading is a field label or differs between the two notebooks."""

PORT_NOTE = "<font size = 4>**LabConstrictor-CAREamics:** {text}"
LOCAL_NOTE = "<font size = 4>**JupyterLab users (LabConstrictor app):** {text}"
CAREAMICS_SOURCE = (
    "<font size = 4>This version of the notebook runs on **CAREamics** (PyTorch): https://github.com/CAREamics/careamics"
    " (documentation: https://careamics.github.io). Please also cite CAREamics when you use it."
)
COMMON_NOTES = {
    1: LOCAL_NOTE.format(
        text="run a cell with its ▶ button or Shift+Enter; the code of each cell is hidden (it is in the "
        "`labconstrictor_careamics` package). Most cells show a form: fill it in, then click its button (Run, Plot, "
        "Show...) to run the step; training (4.2) and the loss plot (5.1) start as soon as their cell runs. Your files "
        "are on your computer, and relative paths start from `~/LabConstrictor-CAREamics`."
    ),
    4: LOCAL_NOTE.format(
        text="the app installed CAREamics and its dependencies already; the cell below does nothing outside Colab."
    ),
    6: LOCAL_NOTE.format(text="there is no runtime to restart; continue with section 1.3."),
    9: LOCAL_NOTE.format(
        text="this section is only needed on Google Colab. Training uses an NVIDIA GPU (Windows, "
        "Linux) or Apple Silicon's GPU (MPS) when there is one, otherwise the CPU (slower)."
    ),
    12: LOCAL_NOTE.format(
        text="your files are on your computer, so there is no Drive to mount. Use folder paths on "
        "your computer below; relative paths start from `~/LabConstrictor-CAREamics`."
    ),
    22: PORT_NOTE.format(
        text="the pretrained model must be a model folder written by this app (`weights_best.ckpt`, "
        "`weights_last.ckpt`) or a CAREamics BioImage Model Zoo `.zip`, of the same kind as the model "
        "you train. Models trained with the TensorFlow ZeroCostDL4Mic notebooks (`.h5` weights) "
        "cannot be loaded by CAREamics. The learning rate is recovered from models trained with this app, as from "
        "ZeroCostDL4Mic models."
    ),
    25: PORT_NOTE.format(
        text="if a model of the same name exists, tick `overwrite_existing_model` to replace it (the "
        "notebook no longer deletes it without asking). A model folder that overlaps your data is refused."
    ),
    27: PORT_NOTE.format(
        text="the model folder holds `weights_best.ckpt` and `weights_last.ckpt`, the training "
        "history and report, and a BioImage Model Zoo zip (`<model_name>_BMZ.zip`) that napari "
        "(napari-careamics), the app's Fiji and napari tools, and the BioImage Model Zoo can open. "
        "The Fiji CSBDeep/N2V plugins (TensorFlow) cannot open it. In the app, the model is saved on your computer in "
        "`model_path`. Training starts as soon as the cell runs; interrupting the kernel (■) stops it and keeps the "
        "weights saved so far."
    ),
    33: PORT_NOTE.format(
        text="NRMSE is now the root mean squared error of the normalised images. ZeroCostDL4Mic "
        "reported the square root of the mean *absolute* error under that name, so the values differ "
        "from QC tables made with ZeroCostDL4Mic."
    ),
    40: LOCAL_NOTE.format(text="your predictions are already on your computer, in `Result_folder`."),
}
N2V_NOTES = {
    **COMMON_NOTES,
    17: PORT_NOTE.format(
        text="the defaults point to the example dataset of the next cell. `number_of_steps` 0 means "
        "one pass over the patches per epoch. New, optional: `Use_N2V2` (N2V2, Höck et al. 2022, "
        "fewer checkerboard artefacts), `struct_n2v_axes` / `struct_n2v_span` (structN2V, Broaddus "
        "et al. 2020, for noise correlated along rows or columns), and `accelerator` (`auto` uses the "
        "GPU when there is one)."
    ),
}
CARE_NOTES = {
    **COMMON_NOTES,
    17: PORT_NOTE.format(
        text="the defaults point to the example dataset of the next cell. `accelerator` (new) "
        "chooses the device; `auto` uses the GPU when there is one. CAREamics trains CARE with a mean "
        "absolute error loss (csbdeep used a probabilistic Laplace loss) and normalises the images "
        "with the mean and standard deviation of the training set."
    ),
}
N2V_CHANGES = {
    0: (
        (
            "<font size = 4>And source code found in: https://github.com/juglab/n2v\n",
            f"<font size = 4>And source code found in: https://github.com/juglab/n2v\n\n{CAREAMICS_SOURCE}\n",
        ),
    ),
    17: (("Evaluate the performance after training (see 4.3.).", "Evaluate the performance after training (see 5)."),),
}
CARE_CHANGES = {
    0: (
        (
            "<font size = 4>And source code found in: https://github.com/csbdeep/csbdeep\n",
            f"<font size = 4>And source code found in: https://github.com/csbdeep/csbdeep\n\n{CAREAMICS_SOURCE}\n",
        ),
    ),
    17: (
        (
            "Evaluate the performance after training (see 5). **Default value: 50**",
            "Evaluate the performance after training (see 5). **Default value: 100**",
        ),
        ("divisible by 8. **Default value: 128**", "divisible by 8. **Default value: 64**"),
    ),
    20: (
        (
            "<font size = 4>Data augmentation is performed here by [Augmentor.](https://github.com/mdbloice/Augmentor)",
            "<font size = 4>Data augmentation is performed here with the operations of "
            "[Augmentor](https://github.com/mdbloice/Augmentor), reimplemented in this app with scikit-image.",
        ),
    ),
}
"""The only edits to upstream's markdown, by cell index: CAREamics is named and cited; CARE 2D's documented defaults
(50 epochs, patch 128) are corrected to those its code used (100, 64); Augmentor is reimplemented; Noise2Void's
"see 4.3." points to section 5 (there is no section 4.3)."""

NOTEBOOKS = (
    Notebook(
        "n2v",
        "Noise2Void_2D_ZeroCostDL4Mic_1.16.2.ipynb",
        "Noise2Void_2D_CAREamics",
        "Noise2Void_2D",
        "Noise2Void 2D",
        N2V_CHANGES,
        N2V_NOTES,
    ),
    Notebook(
        "care",
        "CARE_2D_ZeroCostDL4Mic_1.15.3.ipynb",
        "CARE_2D_CAREamics",
        "CARE_2D",
        "CARE 2D",
        CARE_CHANGES,
        CARE_NOTES,
    ),
)


def extra_log(notebook: Notebook) -> str:
    """Return the version-log entry of this port."""
    return (
        f"<font size = 4>**LabConstrictor-CAREamics v{VERSION}** (port of {notebook.network} "
        f"{notebook.reference.rsplit('_', 1)[1].removesuffix('.ipynb')}): the notebook runs on CAREamics (PyTorch), "
        "locally in JupyterLab (LabConstrictor installer) and on Google Colab; the code lives in the "
        "`labconstrictor_careamics` package, also used by the Fiji and napari tools. The entries below describe the "
        "TensorFlow ZeroCostDL4Mic notebook. Every difference from "
        f"ZeroCostDL4Mic is listed in the [CHANGELOG](https://github.com/{REPOSITORY}/blob/main/CHANGELOG.md)."
    )


HIDDEN_CODE = {
    "cellView": "form",
    "collapsed": False,
    "jupyter": {"source_hidden": True},
    "jupyterlabHideCode": {"locked": True},
}
"""Code-cell metadata that the template's hide_code_cells.py sets (CI and the installer run it on every notebook)."""


def _cell(cell_type: str, source: str) -> dict[str, object]:
    """Return a notebook cell (code cells hidden as Colab forms, no outputs)."""
    cell: dict[str, object] = {"cell_type": cell_type, "metadata": {}, "source": source.splitlines(keepends=True)}
    if cell_type == "code":
        cell.update(execution_count=None, outputs=[], metadata=dict(HIDDEN_CODE))
    return cell


def title_of(source: str, default: str) -> str:
    """Return the first ``#@markdown`` heading of an original cell, without the markup."""
    for line in source.splitlines():
        match = re.match(r"\s*#\s*@markdown\s*#*\s*(.+)", line)
        if match:
            return match.group(1).strip()
    return default


def version_cell(notebook: Notebook) -> str:
    """Return the template's version cell (``.tools/docs/notebook_upload.md``) with this notebook's name and version."""
    text = (ROOT / ".tools" / "docs" / "notebook_upload.md").read_text(encoding="utf-8")
    snippet = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    if snippet is None:
        raise ValueError("the version cell snippet was not found in .tools/docs/notebook_upload.md")
    code = snippet.group(1).replace('current_version = "0.0.1"', f'current_version = "{VERSION}"')
    code = re.sub(r'notebook_name = "Notebook_template".*', f'notebook_name = "{notebook.name}"', code)
    return "# @title Notebook version\n" + code.split("\n", 1)[1].rstrip() + "\n"


def install_cell(notebook: Notebook) -> str:
    """Return section 1.1: install on Colab only (the app installed everything locally), then restart the runtime.

    The app's package is installed with ``--no-deps``: its requirements (written by the template for the installer:
    torch, ipywidgets 8, pandas 3...) would replace Colab's own packages. CAREamics and the few packages Colab lacks
    are installed explicitly. Colab's PyTorch is kept when CAREamics accepts it (torch < 2.14, torchvision <= 0.26);
    otherwise torch 2.11 / torchvision 0.26 come from the PyTorch CUDA index. Running the cell again once this version
    is installed does nothing (no second restart).
    """
    packages = ", ".join(f'"{package}"' for package in COLAB_PACKAGES)
    fallback = ", ".join(f'"{package}"' for package in TORCH_FALLBACK)
    return f"""# @title Install {notebook.network.split()[0]} (CAREamics) and dependencies
import subprocess
import sys

if "google.colab" in sys.modules:
    from importlib.metadata import PackageNotFoundError, version

    def _release(name):
        return tuple(int(part) for part in version(name).split("+")[0].split(".")[:2])

    try:
        installed = version("labconstrictor_careamics")
    except PackageNotFoundError:
        installed = None
    if installed == "{VERSION}":
        print("LabConstrictor-CAREamics {VERSION} is already installed: continue with section 1.3.")
    else:
        pip = [sys.executable, "-m", "pip", "install", "-q"]
        if _release("torch") >= (2, 14) or _release("torchvision") > (0, 26):
            print("Colab's PyTorch is too new for CAREamics 0.3.5: installing torch 2.11 (CUDA 12.8).")
            subprocess.run([*pip, {fallback}, "--index-url", "{TORCH_INDEX}"], check=True)
        subprocess.run([*pip, {packages}], check=True)
        subprocess.run([*pip, "--no-deps", "git+https://github.com/{REPOSITORY}@{VERSION}"], check=True)
        print("Installed: the runtime now restarts (section 1.2).")
        exit(0)
else:
    print("Running locally: LabConstrictor-CAREamics and its dependencies were installed with the app.")
"""


EXAMPLE_CELL = "# @title Download the example dataset (optional)\nnotebook.download_example_data(session);\n"
EXAMPLE_NOTE = PORT_NOTE.format(
    text="the cell below puts the lab's example dataset (Zenodo, CC-BY 4.0) into `data/`. In the app it copies a "
    "small part shipped with the app, so it works offline (tick `download_full_dataset` for all of it); on Colab it "
    "downloads the whole dataset (9 MB for Noise2Void, 179 MB for CARE)."
)


def changed_text(notebook: Notebook, index: int, source: str) -> str:
    """Return markdown cell *index* with its text changes; refuse an old text not found exactly once.

    Raises
    ------
    ValueError
        If an old text does not occur exactly once (the reference notebook and the change list disagree).
    """
    for old, new in notebook.text_changes.get(index, ()):
        if source.count(old) != 1:
            raise ValueError(f"{notebook.name} cell {index}: {old!r} occurs {source.count(old)} times, expected once")
        source = source.replace(old, new)
    return source


def _code(notebook: Notebook, index: int, source: str) -> str:
    """Return the replacement of original code cell *index*."""
    if index == 5:
        return install_cell(notebook)
    step = STEPS[index].format(algorithm=notebook.algorithm)
    return f"# @title {TITLES.get(index) or title_of(source, 'Run this cell')}\n{step};\n"


def build(notebook: Notebook) -> dict[str, object]:
    """Return *notebook* as a dictionary."""
    reference = json.loads((ROOT / "tests" / "reference" / notebook.reference).read_text(encoding="utf-8"))
    cells = [_cell("code", version_cell(notebook))]
    last_markdown = max(i for i, c in enumerate(reference["cells"]) if c["cell_type"] == "markdown")
    for index, original in enumerate(reference["cells"]):
        source = "".join(original["source"])
        if original["cell_type"] == "markdown":
            if index == last_markdown:
                cells.append(_cell("markdown", extra_log(notebook)))
            cells.append(_cell("markdown", changed_text(notebook, index, source)))
            if index in notebook.notes:
                cells.append(_cell("markdown", notebook.notes[index]))
            continue
        if index == EXAMPLE_CELL_BEFORE:
            cells += [_cell("markdown", EXAMPLE_NOTE), _cell("code", EXAMPLE_CELL)]
        cells.append(_cell("code", _code(notebook, index, source)))
    metadata = {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 0}


def rendered(notebook: Notebook) -> str:
    """Return the notebook file's text exactly as nbformat writes it (as the template's hide_code_cells.py does)."""
    import nbformat

    text = nbformat.writes(nbformat.from_dict(build(notebook)))
    return text if text.endswith("\n") else text + "\n"


def main() -> int:
    """Write the notebooks; with ``--check``, only report whether the files are current."""
    status = 0
    for notebook in NOTEBOOKS:
        text = rendered(notebook)
        if "--check" in sys.argv:
            current = notebook.path.is_file() and notebook.path.read_text(encoding="utf-8") == text
            print(f"{notebook.name}: " + ("current" if current else "out of date: run python tools/build_notebooks.py"))
            status |= 0 if current else 1
            continue
        notebook.path.parent.mkdir(parents=True, exist_ok=True)
        notebook.path.write_text(text, encoding="utf-8")
        print(f"wrote {notebook.path.relative_to(ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
