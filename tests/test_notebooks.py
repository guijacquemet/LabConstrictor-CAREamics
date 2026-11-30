"""The generated notebooks: current, faithful to upstream's forms, portable (Colab and JupyterLab)."""

import json
import re

import pytest

import build_notebooks
from labconstrictor_careamics import notebook as steps
from labconstrictor_careamics.notebook import forms

NOTEBOOKS = {nb.algorithm: nb for nb in build_notebooks.NOTEBOOKS}
FORM_STEPS = {
    18: "training_parameters",
    21: "data_augmentation",
    23: "pretrained_weights",
    30: "choose_qc_model",
    34: "quality_control",
    37: "predictions",
}
CHANGED_DEFAULTS = {
    # The training paths point to the example dataset; model_path to "models" (upstream: empty strings).
    "Training_source",
    "Training_target",
    "model_path",
}


def upstream_params(nb, index):
    reference = json.loads((build_notebooks.ROOT / "tests" / "reference" / nb.reference).read_text())
    source = "".join(reference["cells"][index]["source"])
    params = {}
    for line in source.splitlines():
        match = re.match(r"\s*(\w+)\s*=\s*(.+?)\s*#\s*@param", line)
        if match:
            params[match.group(1)] = match.group(2)
    return params


def form_of(monkeypatch, algorithm, step):
    monkeypatch.setattr(forms.Form, "show", lambda self: self)
    session = steps.Session(algorithm)
    return getattr(steps, step)(session)


@pytest.mark.parametrize("algorithm", ["n2v", "care"])
def test_notebooks_are_current(algorithm):
    nb = NOTEBOOKS[algorithm]
    assert nb.path.read_text(encoding="utf-8") == build_notebooks.rendered(nb)


@pytest.mark.parametrize("algorithm", ["n2v", "care"])
@pytest.mark.parametrize("index", sorted(FORM_STEPS))
def test_every_upstream_parameter_is_in_the_form_with_its_default(monkeypatch, algorithm, index):
    nb = NOTEBOOKS[algorithm]
    form = form_of(monkeypatch, algorithm, FORM_STEPS[index])
    values = form.values()
    for name, raw in upstream_params(nb, index).items():
        assert name in values, f"{name} of cell {index} is missing"
        if name in CHANGED_DEFAULTS:
            continue
        default = raw.split("#")[0].strip()
        expected = eval(default) if not default.startswith("Single_Images") else "Single_Images"  # noqa: S307
        assert values[name] == expected, f"{name}: {values[name]!r} != upstream {expected!r}"


@pytest.mark.parametrize("algorithm", ["n2v", "care"])
def test_markdown_is_upstream_word_for_word_except_listed_changes(algorithm):
    nb = NOTEBOOKS[algorithm]
    reference = json.loads((build_notebooks.ROOT / "tests" / "reference" / nb.reference).read_text())
    built = "\n".join("".join(c["source"]) for c in build_notebooks.build(nb)["cells"] if c["cell_type"] == "markdown")
    for index, cell in enumerate(reference["cells"]):
        if cell["cell_type"] == "markdown":
            assert build_notebooks.changed_text(nb, index, "".join(cell["source"])) in built


@pytest.mark.parametrize("algorithm", ["n2v", "care"])
def test_code_cells_are_portable(algorithm):
    cells = build_notebooks.build(NOTEBOOKS[algorithm])["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in code[1:]:  # the template's version cell is exempt (it imports ipywidgets, yaml, requests)
        assert source.startswith("# @title ")
        assert not re.search(r"^\s*[!%]", source, re.MULTILINE), "no IPython magics"
        if "google.colab" in source or "pip" in source:
            assert 'if "google.colab" in sys.modules:' in source
    assert all(c["metadata"]["jupyter"]["source_hidden"] for c in cells if c["cell_type"] == "code")
    assert all(not c["outputs"] for c in cells if c["cell_type"] == "code")


def test_version_cell_names_the_notebook():
    for nb in build_notebooks.NOTEBOOKS:
        version = "".join(build_notebooks.build(nb)["cells"][0]["source"])
        assert f'notebook_name = "{nb.name}"' in version
        assert f'current_version = "{build_notebooks.VERSION}"' in version


def test_colab_install_keeps_colab_packages():
    """The app's requirements (torch, ipywidgets 8, pandas 3) must not replace Colab's: the package goes --no-deps."""
    for nb in build_notebooks.NOTEBOOKS:
        cell = build_notebooks.install_cell(nb)
        assert '"--no-deps", "git+https://github.com/' in cell
        assert f'installed == "{build_notebooks.VERSION}"' in cell
        assert "exit(0)" in cell


def test_every_upstream_markdown_instruction_is_in_the_forms(monkeypatch):
    """Upstream's #@markdown lines inside the form cells are shown as headings (notebook audit M2)."""
    for algorithm, nb in NOTEBOOKS.items():
        reference = json.loads((build_notebooks.ROOT / "tests" / "reference" / nb.reference).read_text())
        for index, step in FORM_STEPS.items():
            form = form_of(monkeypatch, algorithm, step)
            shown = " ".join(row.value for row in form.rows if type(row).__name__ == "HTML")
            source = "".join(reference["cells"][index]["source"]).splitlines()
            lines = [re.sub(r"^\s*#\s*@markdown\s*#*\s*", "", line).strip() for line in source if "@markdown" in line]
            for line in lines[1:] if index != 21 or algorithm == "care" else lines:
                assert line.replace('"', "&quot;") in shown, f"{algorithm} cell {index}: {line!r}"
