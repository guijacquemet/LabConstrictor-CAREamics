"""Notebook section 6: predictions on unseen images and their inspection (cells 37 and 39 of both notebooks)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from labconstrictor_careamics import data, model, plotting, predict
from labconstrictor_careamics.notebook.forms import Field, Form, message, show_figure
from labconstrictor_careamics.notebook.session import Session


def predictions(session: Session) -> Form:
    """Section 6.1: predict every image of a folder with the chosen model (cell 37)."""

    def run(values: dict[str, Any]) -> None:
        source = session.model_from_choice(values["Use_the_current_trained_model"], values["Prediction_model_folder"])
        careamist = model.load(source, "best")
        data_folder, result_folder = session.path(values["Data_folder"]), session.path(values["Result_folder"])
        line = _line()
        hooks = predict.Hooks(progress=lambda fraction, text: line(text))
        written = predict.predict_folder(careamist, data_folder, result_folder, values["Data_type"], hooks)
        session.last_prediction_folder = (data_folder, result_folder)
        message(f"Prediction completed: {len(written)} image(s) saved in {result_folder}")

    fields = [
        Field("Data_folder", ""),
        Field("Result_folder", ""),
        Field("Data_type", "Single_Images", "choice", predict.DATA_TYPES),
        Field("Use_the_current_trained_model", True, "bool"),
        Field("Prediction_model_folder", ""),
    ]
    return Form(
        "Provide the path to your dataset and to the folder where the predictions are saved", fields, run
    ).show()


def inspect_predictions(session: Session) -> Form:
    """Section 6.2: show an input and its prediction side by side; any image of the folder, any plane (cell 39).

    Upstream showed one random image (and plane 1 of a stack, which failed for one-plane stacks).
    """
    names: list[str] = []
    if session.last_prediction_folder is not None:
        names = [path.name for path in data.image_files(session.last_prediction_folder[1], "results")]

    def run(values: dict[str, Any]) -> None:
        if session.last_prediction_folder is None:
            raise ValueError("run section 6.1 first")
        data_folder, result_folder = session.last_prediction_folder
        name = values["image"] or names[0]
        source, prediction = data.read_image(data_folder / name), data.read_image(result_folder / name)
        plane = min(max(values["plane"], 0), source.shape[0] - 1) if source.ndim == 3 else 0
        show_figure(plotting.prediction_pair(source, prediction, plane))

    fields = [Field("image", names[0] if names else "", "choice" if names else "text", names), Field("plane", 0, "int")]
    return Form("Display an input and its corresponding predicted output", fields, run, "Show").show()


def _line() -> Callable[[str], None]:
    """Return a function rewriting one line of text in place."""
    from labconstrictor_careamics.notebook.training_steps import message_line

    return message_line()
