"""The notebooks' steps: one function per code cell of ZeroCostDL4Mic Noise2Void 2D 1.16.2 and CARE 2D 1.15.3.

Each code cell of the two notebooks calls one of these functions, which shows the cell's form (upstream's parameter
names and defaults) and runs the step with the package.
"""

from __future__ import annotations

from labconstrictor_careamics.notebook.evaluation_steps import choose_qc_model, loss_curves, quality_control
from labconstrictor_careamics.notebook.prediction_steps import inspect_predictions, predictions
from labconstrictor_careamics.notebook.session import Session, on_colab
from labconstrictor_careamics.notebook.setup_steps import (
    check_gpu,
    download_example_data,
    load_dependencies,
    mount_drive,
)
from labconstrictor_careamics.notebook.training_steps import (
    data_augmentation,
    prepare_training,
    pretrained_weights,
    start_training,
    training_parameters,
)

__all__ = [
    "Session",
    "check_gpu",
    "choose_qc_model",
    "data_augmentation",
    "download_example_data",
    "inspect_predictions",
    "load_dependencies",
    "loss_curves",
    "mount_drive",
    "on_colab",
    "predictions",
    "prepare_training",
    "pretrained_weights",
    "quality_control",
    "start_training",
    "training_parameters",
]
