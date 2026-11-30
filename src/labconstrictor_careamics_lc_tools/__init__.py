"""LabConstrictor tools bridge for LabConstrictor-CAREamics: what Fiji and napari list.

This module only declares the tools and delegates to ``labconstrictor_careamics`` (the science package). Following
the LabConstrictor-Tools rules, only the standard library and ``labconstrictor_tools`` are imported at module level;
PyTorch and CAREamics are imported inside the package when a tool runs. Large images are predicted in tiles
automatically. A model is a model folder written by the notebooks or these tools, or a CAREamics BioImage Model Zoo
zip.
"""

from __future__ import annotations

from typing import Annotated, Literal

from labconstrictor_tools import (
    Advanced,
    Axes,
    Description,
    EnabledWhen,
    File,
    Folder,
    Group,
    Image,
    ImageOut,
    Max,
    MessageOut,
    Min,
    Name,
    PickChannel,
    Replace,
    TableOut,
    tool,
)

ModelSource = Literal["Model folder", "BioImage Model Zoo zip"]
Source = Annotated[
    ModelSource,
    Group("Model"),
    Description("A model folder trained with this app (notebook or tools), or a CAREamics BioImage Model Zoo .zip"),
]
ModelFolder = Annotated[
    Folder | None,
    Group("Model"),
    EnabledWhen("model_source", "Model folder"),
    Description("Folder of a Noise2Void or CARE model trained with this app (contains weights_best.ckpt)"),
]
ModelZip = Annotated[
    File | None,
    Group("Model"),
    EnabledWhen("model_source", "BioImage Model Zoo zip"),
    Description("A CAREamics model exported to the BioImage Model Zoo (.zip)"),
]
Weights = Annotated[
    Literal["best", "last"],
    Group("Model"),
    Advanced(),
    Description("Weights of a model folder: lowest validation loss (best) or the last epoch (last)"),
]
ModelName = Annotated[str, Group("Model"), Description("Name of the new model (a new subfolder of the model folder)")]
Overwrite = Annotated[
    bool, Group("Model"), Description("Replace an existing model folder of the same name (it is deleted first)")
]
Epochs = Annotated[
    int,
    Min(1),
    Group("Training"),
    Description(
        "Passes over the training patches. Training is much faster on an NVIDIA GPU or Apple Silicon; on a CPU, "
        "start with a few epochs"
    ),
]
PatchSize = Annotated[
    int, Min(16), Max(512), Group("Training"), Description("Side of the square training patches (multiple of 8)")
]
TrainingOutputs = tuple[
    Annotated[TableOut, Name("training_curve"), Replace()],
    Annotated[MessageOut, Name("summary")],
]


def _choice(model_source: str, model_folder: object, model_zip: object, weights: str = "best") -> object:
    """Return the bridge's model choice (imported lazily: the package is heavy only when a tool runs)."""
    from pathlib import Path

    from labconstrictor_careamics import bridge

    folder = Path(str(model_folder)) if model_folder else None
    zip_file = Path(str(model_zip)) if model_zip else None
    return bridge.ModelChoice(model_source, folder, zip_file, weights)


@tool("CAREamics: Denoise / restore image")
def restore_image(
    image: Annotated[Image, Axes("YX"), PickChannel(), Description("Single-channel 2D image (or plane) to restore")],
    model_source: Source = "Model folder",
    model_folder: ModelFolder = None,
    model_zip: ModelZip = None,
    weights: Weights = "best",
) -> tuple[Annotated[ImageOut, Name("careamics_restored"), Replace()], Annotated[MessageOut, Name("summary")]]:
    """Restore an image with a Noise2Void or CARE model (section 6.1 of the notebooks)."""
    from labconstrictor_careamics import bridge

    return bridge.restore(image, _choice(model_source, model_folder, model_zip, weights))  # type: ignore[arg-type]


@tool("CAREamics: Denoise / restore a folder")
def restore_folder(
    data_folder: Annotated[Folder, Group("Data"), Description("Folder of TIFF images or stacks to restore")],
    result_folder: Annotated[
        Folder, Group("Data"), Description("New folder for the results (same file names; never the data folder)")
    ],
    model_source: Source = "Model folder",
    model_folder: ModelFolder = None,
    model_zip: ModelZip = None,
    weights: Weights = "best",
) -> tuple[Annotated[TableOut, Name("restored_files"), Replace()], Annotated[MessageOut, Name("summary")]]:
    """Restore every image of a folder, stacks plane by plane (section 6.1 of the notebooks)."""
    from labconstrictor_careamics import bridge

    choice = _choice(model_source, model_folder, model_zip, weights)
    return bridge.restore_folder(data_folder, result_folder, choice)  # type: ignore[arg-type]


@tool("CAREamics: Train Noise2Void")
def train_noise2void(
    image: Annotated[
        Image | None,
        Axes("YX"),
        PickChannel(),
        Group("Data"),
        Description("Train on this noisy image (Noise2Void needs no clean images); unset to use a folder"),
    ] = None,
    training_folder: Annotated[
        Folder | None, Group("Data"), Description("Or: a folder of noisy TIFF images (used when no image is set)")
    ] = None,
    model_folder: Annotated[
        Folder | None, Group("Model"), Description("Existing folder in which the model is created")
    ] = None,
    model_name: ModelName = "n2v_model",
    number_of_epochs: Epochs = 100,
    patch_size: PatchSize = 64,
    use_n2v2: Annotated[
        bool, Group("Training"), Description("N2V2 (Höck et al. 2022): fewer checkerboard artefacts")
    ] = False,
    overwrite: Overwrite = False,
) -> tuple[
    Annotated[TableOut, Name("training_curve"), Replace()],
    Annotated[ImageOut, Name("n2v_denoised"), Replace()],
    Annotated[MessageOut, Name("summary")],
]:
    """Train a Noise2Void 2D model as sections 3-4 of the notebook do, on the open image or a folder.

    Uses the notebook's default advanced parameters (batch size 128, 10 % validation, learning rate 0.0004) and
    augmentation (rotations and flips). Trained on the open image, the tool also returns that image denoised.
    """
    from labconstrictor_careamics import bridge_train

    return bridge_train.train_noise2void(
        image, training_folder, model_folder, model_name, number_of_epochs, patch_size, use_n2v2, overwrite
    )


@tool("CAREamics: Train CARE")
def train_care(
    training_source: Annotated[Folder, Group("Data"), Description("Folder of low-quality (e.g. noisy) TIFF images")],
    training_target: Annotated[
        Folder, Group("Data"), Description("Folder of the matching high-quality images, with the same file names")
    ],
    model_folder: Annotated[Folder, Group("Model"), Description("Existing folder in which the model is created")],
    model_name: ModelName = "care_model",
    number_of_epochs: Epochs = 100,
    patch_size: PatchSize = 64,
    number_of_patches: Annotated[
        int, Min(1), Group("Training"), Description("Random patches taken from each image pair")
    ] = 50,
    overwrite: Overwrite = False,
) -> TrainingOutputs:
    """Train a CARE 2D model on paired images as sections 3-4 of the notebook do.

    Uses the notebook's default advanced parameters (batch size 16, 10 % validation, learning rate 0.0004), without
    augmentation (its default).
    """
    from labconstrictor_careamics import bridge_train

    return bridge_train.train_care(
        training_source,
        training_target,
        model_folder,
        model_name,
        number_of_epochs,
        patch_size,
        number_of_patches,
        overwrite,
    )


@tool("CAREamics: Quality control on a folder")
def quality_control(
    test_source: Annotated[Folder, Group("Data"), Description("Folder of test images (TIFF) the model did not see")],
    test_target: Annotated[
        Folder, Group("Data"), Description("Folder of their high-quality ground truth (same file names)")
    ],
    model_source: Source = "Model folder",
    model_folder: ModelFolder = None,
    model_zip: ModelZip = None,
) -> tuple[Annotated[TableOut, Name("qc_metrics"), Replace()], Annotated[MessageOut, Name("summary")]]:
    """Compare the model's predictions with ground truth (section 5.2 of the notebooks: SSIM, NRMSE, PSNR)."""
    from labconstrictor_careamics import bridge

    choice = _choice(model_source, model_folder, model_zip)
    return bridge.quality_control(choice, test_source, test_target)  # type: ignore[arg-type]


@tool("CAREamics: Check this installation")
def check_installation() -> tuple[Annotated[MessageOut, Name("readout")], Annotated[TableOut, Name("details")]]:
    """Check memory, disk, GPU and PyTorch in this app's environment."""
    from labconstrictor_tools import diagnostics

    from labconstrictor_careamics import bridge

    checks = diagnostics.run_checks(benchmark=False, extra=[bridge.torch_checks])
    return diagnostics.summary(checks), diagnostics.rows(checks)
