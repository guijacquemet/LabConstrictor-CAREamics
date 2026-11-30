"""Notebook sections 3.1–4.2: parameters, augmentation, pretrained weights and training (cells 18–28).

One function per upstream code cell; each shows the cell's form, with upstream's parameter names and defaults
(Noise2Void 2D 1.16.2 or CARE 2D 1.15.3, by the session's algorithm).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from IPython.display import display

import labconstrictor_careamics
from labconstrictor_careamics import config, data, datasets, environment, history, model, plotting, report, train
from labconstrictor_careamics.notebook.forms import Field, Form, heading, message, show_figure
from labconstrictor_careamics.notebook.session import Session

EXAMPLE = {name: f"data/{dataset.folder}" for name, dataset in datasets.DATASETS.items()}


def _settings(algorithm: str, values: dict[str, Any]) -> config.N2VSettings | config.CARESettings:
    """Return the training settings of the section 3.1 form, with the default advanced parameters when ticked."""
    common = {
        "number_of_epochs": values["number_of_epochs"],
        "patch_size": values["patch_size"],
        "use_default_advanced_parameters": values["Use_Default_Advanced_Parameters"],
        "batch_size": values["batch_size"],
        "number_of_steps": values["number_of_steps"],
        "percentage_validation": values["percentage_validation"],
        "initial_learning_rate": values["initial_learning_rate"],
    }
    if algorithm == "care":
        return config.care_with_defaults(config.CARESettings(number_of_patches=values["number_of_patches"], **common))
    extra = {
        "use_n2v2": values["Use_N2V2"],
        "struct_n2v_axes": values["struct_n2v_axes"],
        "struct_n2v_span": values["struct_n2v_span"],
    }
    return config.n2v_with_defaults(config.N2VSettings(**common, **extra))


def _parameter_fields(algorithm: str) -> list[Field]:
    """Return the fields of section 3.1 (cell 18) for *algorithm*."""
    dataset = datasets.DATASETS[algorithm]
    care = algorithm == "care"
    paths = [
        heading("Path to training images:" if care else "Path to training image(s):"),
        Field("Training_source", f"{EXAMPLE[algorithm]}/{dataset.training_source}"),
    ]
    if care:
        paths.append(Field("Training_target", f"{EXAMPLE[algorithm]}/{dataset.training_target}"))
    defaults = config.N2VSettings() if algorithm == "n2v" else config.CARESettings()
    fields = [
        *paths,
        heading("Name of the model and path to model folder:" if care else "Model name and path:"),
        Field("model_name", ""),
        Field("model_path", "models"),
        heading("Training Parameters"),
        heading("Number of epochs:"),
        Field("number_of_epochs", defaults.number_of_epochs, "int"),
        heading("Patch size (pixels) and number" if care else "Patch size (pixels)"),
        Field("patch_size", defaults.patch_size, "int"),
    ]
    if care:
        fields.append(Field("number_of_patches", 50, "int"))
    fields += [
        heading("Advanced Parameters"),
        Field("Use_Default_Advanced_Parameters", True, "bool"),
        heading("If not, please input:"),
        Field("batch_size", defaults.batch_size, "int"),
        Field("number_of_steps", 0, "int", help="0: one pass over the training patches per epoch"),
        Field("percentage_validation", 10, "int"),
        Field("initial_learning_rate", 0.0004, "float"),
    ]
    if algorithm == "n2v":
        fields += [
            heading("Noise2Void variants (new in this version, optional):"),
            Field("Use_N2V2", False, "bool", help="N2V2 (Höck et al. 2022): fewer checkerboard artefacts"),
            Field(
                "struct_n2v_axes",
                "none",
                "choice",
                config.STRUCT_N2V_AXES,
                help="structN2V (Broaddus et al. 2020): for noise correlated along rows or columns",
            ),
            Field("struct_n2v_span", 5, "int"),
        ]
    return [
        *fields,
        Field(
            "accelerator",
            "auto",
            "choice",
            environment.ACCELERATORS,
            help="auto: NVIDIA GPU or Apple Silicon GPU when there is one, else the CPU",
        ),
    ]


def training_parameters(session: Session) -> Form:
    """Section 3.1: paths, model name and training parameters; shows a training image (cell 18)."""

    def run(values: dict[str, Any]) -> None:
        if not values["model_name"].strip():
            raise ValueError("give the model a name (model_name)")
        session.training_source = session.path(values["Training_source"])
        files = data.image_files(session.training_source, "training source")
        if session.algorithm == "care":
            session.training_target = session.path(values["Training_target"])
            files = [pair[0] for pair in data.image_pairs(session.training_source, session.training_target)]
        session.model_folder = session.path(values["model_path"]) / values["model_name"].strip()
        train.check_model_folder(session.model_folder, [session.training_source, session.training_target])
        session.settings = _settings(session.algorithm, values)
        session.accelerator = environment.accelerator(values["accelerator"])
        if values["Use_Default_Advanced_Parameters"]:
            message("Default advanced parameters enabled")
        image = data.read_image(files[0])
        message(f"Image dimensions (y,x) = {image.shape}")
        for note in config.decide_patch_size(session.settings.patch_size, image.shape).notes:
            message(note, warning=True)
        if session.model_folder.exists():
            message(f"!! WARNING: {session.model_folder.name} already exists: tick the box in 4.1 to replace it", True)
        target = None
        if session.training_target is not None:
            target = data.read_image(session.training_target / files[0].name)
        name = "N2V2D" if session.algorithm == "n2v" else "CARE2D"
        session.example_figure = session.base_folder / f"TrainingDataExample_{name}.png"
        show_figure(plotting.training_example(image, target, session.example_figure))
        message("Parameters initiated.")

    return Form("Setting main training parameters", _parameter_fields(session.algorithm), run).show()


def _augmentation_fields() -> list[Field]:
    """Return the fields of CARE 2D's section 3.2 (cell 21)."""
    probability = (0.0, 1.0, 0.1)
    return [
        Field("Use_Data_augmentation", False, "bool"),
        heading("Choose a factor by which you want to multiply your original dataset"),
        Field("Multiply_dataset_by", 4, "slider", (1, 30, 1)),
        Field("Save_augmented_images", False, "bool"),
        Field("Saving_path", ""),
        Field("Use_Default_Augmentation_Parameters", True, "bool"),
        heading(
            "If not, please choose the probability of the following image manipulations to be used to augment your "
            "dataset (1 = always used; 0 = disabled ):"
        ),
        heading("Mirror and rotate images"),
        Field("rotate_90_degrees", 1.0, "fslider", probability),
        Field("rotate_270_degrees", 1.0, "fslider", probability),
        Field("flip_left_right", 1.0, "fslider", probability),
        Field("flip_top_bottom", 0.8, "fslider", probability),
        heading("Random image Zoom"),
        Field("random_zoom", 0.0, "fslider", probability),
        Field("random_zoom_magnification", 0.0, "fslider", probability),
        heading("Random image distortion"),
        Field("random_distortion", 0.0, "fslider", probability),
        heading("Image shearing"),
        Field("image_shear", 0.0, "fslider", probability),
        Field("max_image_shear", 1, "slider", (1, 25, 1)),
    ]


def data_augmentation(session: Session) -> Form:
    """Section 3.2: Noise2Void's rotations and flips on or off, or CARE's augmentation settings (cell 21)."""

    def run(values: dict[str, Any]) -> None:
        enabled = values["Use_Data_augmentation"]
        if session.algorithm == "n2v":
            session.augmentation = enabled
        else:
            names = {
                name.lower(): value
                for name, value in values.items()
                if name not in ("Save_augmented_images", "Saving_path")
            }
            session.augmentation = config.default_augmentation(config.CAREAugmentation(**names))
            session.augmented_folder = None
            if enabled and values["Save_augmented_images"]:
                session.augmented_folder = session.path(values["Saving_path"] or ".") / "Augmented_Folder"
        message("Data augmentation enabled" if enabled else "Data augmentation disabled", warning=not enabled)

    n2v = [
        heading("Play this cell to enable or disable data augmentation:"),
        Field("Use_Data_augmentation", True, "bool"),
    ]
    fields = n2v if session.algorithm == "n2v" else _augmentation_fields()
    return Form("Data augmentation", fields, run).show()


def pretrained_weights(session: Session) -> Form:
    """Section 3.3: start from the weights of a model trained with this app (folder) or a BMZ zip (cell 23)."""

    def run(values: dict[str, Any]) -> None:
        session.pretrained = session.pretrained_learning_rate = None
        if not values["Use_pretrained_model"]:
            message("No pretrained network will be used.", warning=True)
            return
        path = session.path(values["pretrained_model_path"])
        weights = values["Weights_choice"]
        model.weights_file(path, weights)
        session.pretrained, session.pretrained_weights = path, weights
        rate, note = history.recovered_learning_rate(path, weights, session.settings.initial_learning_rate)
        session.pretrained_learning_rate = rate
        message(f"Weights found in: {path} ({weights}) will be loaded prior to training ({note}: {rate}).")

    fields = [
        Field("Use_pretrained_model", False, "bool"),
        Field("pretrained_model_choice", "Model_from_file", "choice", ("Model_from_file",)),
        Field("Weights_choice", "best", "choice", ("last", "best")),
        heading('If you chose "Model_from_file", please provide the path to the model folder:'),
        Field("pretrained_model_path", ""),
    ]
    return Form("Loading weights from a pre-trained network", fields, run).show()


def _prepare(session: Session) -> train.TrainingData:
    """Return the training patches of the session (section 4.1)."""
    if session.algorithm == "n2v":
        return train.prepare_n2v(session.training_source, session.settings, bool(session.augmentation))  # type: ignore[arg-type]
    return train.prepare_care(
        session.training_source,  # type: ignore[arg-type]
        session.training_target,  # type: ignore[arg-type]
        session.settings,
        session.augmentation,
        save_to=session.augmented_folder,
    )


def prepare_training(session: Session) -> Form:
    """Section 4.1: make the patches, create the model and load pretrained weights (cell 26)."""

    def run(values: dict[str, Any]) -> None:
        if session.model_folder is None or session.training_source is None:
            raise ValueError("run section 3.1 first")
        train.check_model_folder(
            session.model_folder,
            [session.training_source, session.training_target, session.pretrained, session.augmented_folder],
        )
        if session.model_folder.exists() and not values["overwrite_existing_model"]:
            raise FileExistsError(f"{session.model_folder} already exists: tick overwrite_existing_model or rename it")
        if session.model_folder.exists():
            import shutil

            shutil.rmtree(session.model_folder)
            message(f"!! WARNING: {session.model_folder} already exists and has been removed !!", True)
        session.training = training = _prepare(session)
        for note in training.notes:
            message(note, warning=True)
        rate = session.pretrained_learning_rate or session.settings.initial_learning_rate
        network = model.Network(
            session.model_name,
            training.patch_size,
            session.settings.batch_size,
            session.settings.number_of_epochs,
            training.steps,
            rate,
            train.DEFAULT_SEED,
            session.accelerator,
        )
        session.careamist = train.build(training, session.model_folder, network, session.settings, train.Hooks())
        if session.pretrained is not None:
            model.transfer_weights(session.careamist, session.pretrained, session.pretrained_weights)
        split = training.split
        message(
            f"Number of patches: {split.n_patches} — training: {len(split.x_train)}, validation: {len(split.x_val)}"
        )
        message(f"Number of steps: {training.steps}")
        show_figure(plotting.patch_examples(split.x_train, split.y_train, "Training patches"))
        show_figure(plotting.patch_examples(split.x_val, split.y_val, "Validation patches"))
        session.trained = False
        _training_report(session)
        message("Setup done.")

    fields = [Field("overwrite_existing_model", False, "bool", help="Delete an existing model folder of the same name")]
    return Form("Create the model and dataset objects", fields, run).show()


def _parameters(session: Session) -> tuple[tuple[str, object], ...]:
    """Return the parameter table of the training report."""
    settings, training = session.settings, session.training
    rows: list[tuple[str, object]] = [
        ("number_of_epochs", settings.number_of_epochs),
        ("patch_size", f"{training.patch_size}x{training.patch_size}"),
    ]
    if session.algorithm == "care":
        rows.append(("number_of_patches", settings.number_of_patches))
    rows += [
        ("batch_size", settings.batch_size),
        ("number_of_steps", training.steps),
        ("percentage_validation", settings.percentage_validation),
        ("initial_learning_rate", session.pretrained_learning_rate or settings.initial_learning_rate),
    ]
    if session.algorithm == "n2v":
        rows += [("Use_N2V2", settings.use_n2v2), ("struct_n2v_axes", settings.struct_n2v_axes)]
    return tuple(rows)


def _augmentation_text(session: Session) -> str:
    """Return the report's augmentation sentence."""
    if session.algorithm == "n2v":
        return (
            "The dataset was augmented by default (rotations and flips)."
            if session.augmentation
            else ("No augmentation was used for training.")
        )
    settings = session.augmentation
    if not settings.use_data_augmentation:
        return "No augmentation was used for training."
    return (
        f"The dataset was augmented by a factor of {settings.multiply_dataset_by} (rotation, flipping, zoom, "
        "distortion and shearing with the probabilities of section 3.2)."
    )


def _training_report(session: Session) -> None:
    """Write the training report PDF (before and after training, as upstream)."""
    training = session.training
    sources = [("Training_source", session.training_source)]
    if session.training_target is not None:
        sources.append(("Training_target", session.training_target))
    report.write_training_report(
        report.TrainingReport(
            session.algorithm,
            session.model_folder,
            labconstrictor_careamics.__version__,  # type: ignore[arg-type]
            _parameters(session),
            training.split.n_patches,
            training.image_shape,
            training.patch_size,
            _augmentation_text(session),
            tuple(sources),
            session.pretrained is not None,  # type: ignore[arg-type]
            environment.collect(),
            session.example_figure,
            session.training_seconds,
        ),
        session.model_name,
    )


def start_training(session: Session) -> Form:
    """Section 4.2: train, write the training history and the report, export the BMZ zip (cell 28).

    It runs as soon as its cell runs (as upstream's cell did). Interrupting the kernel stops training and keeps what
    was saved: the best and last weights so far and the training history.
    """

    def run(values: dict[str, Any]) -> None:
        _ = values
        if session.training is None or session.careamist is None or session.model_folder is None:
            raise ValueError("run section 4.1 first")
        epochs = session.settings.number_of_epochs
        progress = message_line()

        def on_epoch(epoch: int, logs: dict[str, float]) -> None:
            loss, val_loss = logs.get("train_loss_epoch", logs.get("train_loss", 0.0)), logs.get("val_loss", 0.0)
            progress(f"Epoch {epoch + 1}/{epochs}: loss {loss:.4f}, val_loss {val_loss:.4f}")

        _set_epoch_hook(session.careamist, on_epoch)
        try:
            result = train.train(
                session.careamist,
                session.training,
                session.model_folder,
                session.settings.batch_size,
                train.DEFAULT_SEED,
            )
        except (KeyboardInterrupt, SystemExit):
            kept = train.save_partial(session.careamist, session.model_folder)
            session.trained = kept
            raise RuntimeError(
                "training was interrupted: "
                + (
                    "the weights and history saved so far are kept"
                    if kept
                    else "no epoch had finished, nothing was saved"
                )
            ) from None
        session.training_seconds, session.trained = result.seconds, True
        hours, minutes, seconds = train.elapsed(result.seconds)
        message(f"Training done. Time elapsed: {hours} hour(s) {minutes} min(s) {seconds} sec(s)")
        _training_report(session)
        description = f"{session.network} model trained with the LabConstrictor-CAREamics notebook."
        try:
            zip_path = train.export_bmz(
                session.careamist,
                session.model_folder,
                session.model_name,
                session.training.split.x_val[0],
                description,
            )
            message(f"BioImage Model Zoo zip: {zip_path}")
        except (ValueError, RuntimeError, OSError) as problem:
            message(f"The model is saved, but its BioImage Model Zoo export failed: {problem}", warning=True)

    return Form("Start training", [], run, "Start training", auto=True).show()


def _set_epoch_hook(careamist: object, on_epoch: Callable[[int, dict[str, float]], None]) -> None:
    """Point the progress callback of *careamist* (made in section 4.1) at *on_epoch*."""
    for callback in careamist.trainer.callbacks:  # type: ignore[attr-defined]
        hooks = getattr(callback, "hooks", None)
        if isinstance(hooks, train.Hooks):
            hooks.on_epoch = on_epoch


def message_line() -> Callable[[str], None]:
    """Return a function that rewrites one line of text in place (training progress)."""
    import ipywidgets as widgets

    line = widgets.HTML()
    display(line)

    def update(text: str) -> None:
        line.value = text

    return update
