"""Forms that replace the Colab ``#@param`` fields, built from core ipywidgets only.

Colab forms do not exist in JupyterLab. Each notebook step shows one :class:`Form`: upstream's ``#@markdown``
instructions (as headings) and fields, with the same names and defaults, and a button that runs the step. Only widgets
and options present in both ipywidgets 7.7 (Colab) and 8 (LabConstrictor) are used: help texts are shown as visible
lines under their field, because ipywidgets 7.7 has no ``tooltip`` option.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import ipywidgets as widgets
from IPython.display import Image, display

_STYLE = {"description_width": "260px"}
_LAYOUT = {"width": "760px"}
EXPECTED_PROBLEMS = (ValueError, FileNotFoundError, FileExistsError, RuntimeError)
"""Problems the person can fix: shown as one red line, without a traceback."""


@dataclass(frozen=True)
class Field:
    """One form field: the upstream parameter *name*, its default and how it is edited.

    ``kind`` is ``text``, ``int``, ``float``, ``bool``, ``choice`` (with ``options``), ``slider`` (integers),
    ``fslider`` (decimals), both with ``options = (min, max, step)``, or ``heading``: upstream's ``#@markdown``
    instruction, whose text is *name* (a heading has no value).
    """

    name: str
    default: Any = None
    kind: str = "text"
    options: Sequence[Any] = ()
    help: str = ""

    def widget(self) -> widgets.Widget:
        """Return the widget editing this field (or showing this heading)."""
        if self.kind == "heading":
            return widgets.HTML(f"<b>{html.escape(self.name)}</b>")
        common: dict[str, Any] = {"description": self.name, "style": _STYLE, "layout": _LAYOUT}
        if self.kind == "bool":
            return widgets.Checkbox(value=bool(self.default), indent=False, **common)
        if self.kind == "int":
            return widgets.IntText(value=int(self.default), **common)
        if self.kind == "float":
            return widgets.FloatText(value=float(self.default), **common)
        if self.kind == "choice":
            return widgets.Dropdown(options=list(self.options), value=self.default, **common)
        if self.kind == "slider":
            low, high, step = self.options
            return widgets.IntSlider(value=int(self.default), min=low, max=high, step=step, **common)
        if self.kind == "fslider":
            low, high, step = self.options
            return widgets.FloatSlider(value=float(self.default), min=low, max=high, step=step, **common)
        return widgets.Text(value=str(self.default), **common)


def heading(text: str) -> Field:
    """Return upstream's ``#@markdown`` instruction *text* as a form heading."""
    return Field(text, kind="heading")


@dataclass
class Form:
    """A titled set of fields, a run button and an output area; ``run`` calls the step with the values.

    With *auto*, the step also runs as soon as the form is shown (field-less steps such as 4.2 and 5.1 then run when
    their cell runs, as upstream's cells did, and "Run all" works); the button runs it again.
    """

    title: str
    fields: Sequence[Field]
    action: Callable[[dict[str, Any]], None]
    button_label: str = "Run"
    auto: bool = False
    controls: dict[str, widgets.Widget] = field(init=False)
    rows: list[widgets.Widget] = field(init=False)
    button: widgets.Button = field(init=False)
    output: widgets.Output = field(init=False)
    succeeded: bool | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.controls, self.rows = {}, []
        for spec in self.fields:
            control = spec.widget()
            self.rows.append(control)
            if spec.kind != "heading":
                self.controls[spec.name] = control
            if spec.help:
                self.rows.append(widgets.HTML(f"<small style='margin-left:268px'>{html.escape(spec.help)}</small>"))
        self.button = widgets.Button(description=self.button_label, button_style="primary", icon="play")
        self.output = widgets.Output()
        self.button.on_click(lambda _: self.run())

    def values(self) -> dict[str, Any]:
        """Return the current value of every field, by parameter name."""
        return {name: control.value for name, control in self.controls.items()}

    def set(self, **values: object) -> Form:
        """Set fields by name (used by tests and scripted runs) and return the form."""
        for name, value in values.items():
            self.controls[name].value = value
        return self

    def run(self) -> bool:
        """Run the step with the current values; show expected problems as one line. Return success.

        While the step runs, the button is disabled and reads "Running…": JupyterLab's kernel indicator does not
        always turn busy for a widget callback (StarDist2D tester report), and a second click must not start it twice.
        """
        self.output.clear_output()
        self.button.disabled, self.button.description, self.button.icon = True, "Running…", "hourglass-half"
        try:
            with self.output:
                try:
                    self.action(self.values())
                except EXPECTED_PROBLEMS as problem:
                    display(widgets.HTML(f"<b style='color:#b00020'>⚠ {html.escape(str(problem))}</b>"))
                    self.succeeded = False
                    return False
            self.succeeded = True
            return True
        finally:
            self.button.disabled, self.button.description, self.button.icon = False, self.button_label, "play"

    def box(self) -> widgets.VBox:
        """Return the form as one widget."""
        title = widgets.HTML(f"<h4 style='margin:4px 0'>{html.escape(self.title)}</h4>")
        return widgets.VBox([title, *self.rows, self.button, self.output])

    def show(self) -> Form:
        """Display the form (and run it when *auto*) and return it."""
        display(self.box())
        if self.auto:
            self.run()
        return self


def message(text: str, warning: bool = False) -> None:
    """Show a short message (orange for a warning, as upstream's ``bcolors.WARNING``); the text is escaped."""
    colour = "#b36b00" if warning else "#1b5e20"
    display(widgets.HTML(f"<span style='color:{colour}'>{html.escape(text)}</span>"))


def show_figure(figure: object) -> None:
    """Show a matplotlib figure as a PNG.

    The package builds figures without pyplot (so nothing is shown twice), and Jupyter only renders those
    when they are turned into an image; this works the same on Colab and in JupyterLab.
    """
    import io

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=90, bbox_inches="tight")  # type: ignore[attr-defined]
    display(Image(buffer.getvalue()))


def show_table(rows: list[dict[str, object]]) -> None:
    """Show rows as a table (pandas' HTML table, numbers rounded to 3 decimals)."""
    import pandas as pd

    display(pd.DataFrame(rows).round(3))
