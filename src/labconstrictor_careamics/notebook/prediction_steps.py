"""Notebook section 6: predictions on unseen images and their inspection (cells 37 and 39 of both notebooks)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from labconstrictor_careamics import data, model, plotting, predict
from labconstrictor_careamics.notebook.evaluation_steps import check_algorithm
from labconstrictor_careamics.notebook.forms import Field, Form, heading, message, show_figure
from labconstrictor_careamics.notebook.session import Session


def predictions(session: Session) -> Form:
    """Section 6.1: predict every image of a folder with the chosen model (cell 37)."""

    def run(values: dict[str, Any]) -> None:
        source = session.model_from_choice(values["Use_the_current_trained_model"], values["Prediction_model_folder"])
        careamist = model.load(source, "best")
        check_algorithm(careamist, session)
        data_folder, result_folder = session.path(values["Data_folder"]), session.path(values["Result_folder"])
        line = _line()
        hooks = predict.Hooks(progress=lambda fraction, text: line(text))
        written = predict.predict_folder(careamist, data_folder, result_folder, values["Data_type"], hooks)
        session.last_prediction_folder = (data_folder, result_folder)
        for path in written:
            print(path.name)
        message(f"Prediction completed: {len(written)} image(s) saved in {result_folder}")

    fields = [
        heading("Path to data to analyse and where predicted output should be saved:"),
        Field("Data_folder", ""),
        Field("Result_folder", ""),
        heading("Are your data single images or stacks?"),
        Field("Data_type", "Single_Images", "choice", predict.DATA_TYPES),
        heading("Do you want to use the current trained model?"),
        Field("Use_the_current_trained_model", True, "bool"),
        heading("If not, please provide the path to the model folder:"),
        Field("Prediction_model_folder", ""),
    ]
    return Form(
        "Provide the path to your dataset and to the folder where the predictions are saved", fields, run
    ).show()


def inspect_predictions(session: Session) -> Form:
    """Section 6.2: show an input and its prediction side by side (cell 39).

    As upstream, a randomly chosen image is shown; a file name can also be typed, and any plane of a stack chosen
    (upstream showed plane 1, which failed on one-plane stacks, and CARE could not show stacks).
    """

    def run(values: dict[str, Any]) -> None:
        if session.last_prediction_folder is None:
            raise ValueError("run section 6.1 first")
        data_folder, result_folder = session.last_prediction_folder
        names = [path.name for path in data.image_files(result_folder, "results")]
        name = values["image"].strip() or names[int(np.random.default_rng().integers(len(names)))]
        if name not in names:
            raise FileNotFoundError(f"{name} is not in {result_folder}; leave the field empty for a random image")
        source, prediction = data.read_image(data_folder / name), data.read_image(result_folder / name)
        plane = min(max(values["plane"], 0), source.shape[0] - 1) if source.ndim == 3 else 0
        message(f"{name}" + (f", plane {plane}" if source.ndim == 3 else ""))
        show_figure(plotting.prediction_pair(source, prediction, plane))

    fields = [
        Field("image", "", help="Leave empty for a randomly chosen image, or type a file name of Result_folder"),
        Field("plane", 0, "int", help="Plane of a stack to show"),
    ]
    return Form("Display a randomly chosen input and its corresponding predicted output", fields, run, "Show").show()


def _line() -> Callable[[str], None]:
    """Return a function rewriting one line of text in place."""
    from labconstrictor_careamics.notebook.training_steps import message_line

    return message_line()
