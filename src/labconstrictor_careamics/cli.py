"""Command line: ``python -m labconstrictor_careamics train-n2v | train-care | predict | qc`` (new in this port).

The same code as the notebooks, with their default advanced parameters; for scripted runs and clusters.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from labconstrictor_careamics import config, data, environment, model, predict, provenance, qc, train


def _parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m labconstrictor_careamics", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train-n2v", "train-care"):
        command = commands.add_parser(name, help=f"train a {'Noise2Void' if name == 'train-n2v' else 'CARE'} 2D model")
        command.add_argument("--source", type=Path, required=True, help="folder of training (noisy) images")
        if name == "train-care":
            command.add_argument("--target", type=Path, required=True, help="folder of high-quality images")
            command.add_argument("--patches", type=int, default=50, help="patches per image pair (default 50)")
        command.add_argument("--model-folder", type=Path, required=True, help="the new model's folder")
        command.add_argument("--epochs", type=int, default=100)
        command.add_argument("--patch-size", type=int, default=64)
        command.add_argument("--accelerator", default="auto", choices=("auto", "gpu", "mps", "cpu"))
    run = commands.add_parser("predict", help="restore every TIFF of a folder (section 6.1)")
    run.add_argument("--model", type=Path, required=True, help="model folder or BMZ zip")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--results", type=Path, required=True)
    run.add_argument("--stacks", action="store_true", help="the images are stacks (Data_type 'Stacks')")
    check = commands.add_parser("qc", help="quality control against ground truth (section 5.2)")
    check.add_argument("--model", type=Path, required=True, help="model folder")
    check.add_argument("--source", type=Path, required=True)
    check.add_argument("--target", type=Path, required=True)
    return parser


def _train(arguments: argparse.Namespace) -> None:
    """Train a model into ``--model-folder``."""
    folder: Path = arguments.model_folder
    if folder.exists():
        raise SystemExit(f"{folder} exists: choose a new model folder")
    accelerator = environment.accelerator(arguments.accelerator)
    train.check_model_folder(folder, [arguments.source, getattr(arguments, "target", None)])
    if arguments.command == "train-n2v":
        settings: config.N2VSettings | config.CARESettings = config.N2VSettings(arguments.epochs, arguments.patch_size)
        training = train.prepare_n2v(arguments.source, settings, augmentation=True)  # type: ignore[arg-type]
    else:
        settings = config.CARESettings(arguments.epochs, arguments.patch_size, arguments.patches)
        training = train.prepare_care(arguments.source, arguments.target, settings, config.CAREAugmentation())
    network = model.Network(
        folder.name,
        training.patch_size,
        settings.batch_size,
        settings.number_of_epochs,
        training.steps,
        settings.initial_learning_rate,
        train.DEFAULT_SEED,
        accelerator,
    )

    def on_epoch(epoch: int, logs: dict[str, float]) -> None:
        print(f"epoch {epoch + 1}: val_loss {logs.get('val_loss', 0.0):.4f}")

    careamist = train.build(training, folder, network, settings, train.Hooks(on_epoch=on_epoch))
    result = train.train(careamist, training, folder, settings.batch_size, train.DEFAULT_SEED)
    train.export_bmz(careamist, folder, folder.name, training.split.x_val[0], "Trained with the command line.")
    inputs = data.image_files(arguments.source, "training source")
    provenance.write_run_file(
        folder,
        "train",
        {
            "command": arguments.command,
            "settings": settings,
            "source": arguments.source,
            "target": getattr(arguments, "target", None),
        },
        inputs,
        environment.collect(),
    )
    print(f"model saved in {folder} ({result.seconds:.0f} s)")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    arguments = _parser().parse_args(argv)
    if arguments.command.startswith("train"):
        _train(arguments)
    elif arguments.command == "predict":
        data_type = "Stacks" if arguments.stacks else "Single_Images"
        written = predict.predict_folder(model.load(arguments.model), arguments.data, arguments.results, data_type)
        provenance.write_run_file(
            arguments.results,
            "predict",
            {"model": arguments.model, "data_type": data_type},
            data.image_files(arguments.data),
            environment.collect(),
        )
        print(f"{len(written)} image(s) restored into {arguments.results}")
    else:
        result = qc.run_qc(
            model.load(arguments.model),
            arguments.source,
            arguments.target,
            qc.qc_folder(arguments.model),
            arguments.model.name,
        )
        inputs = [pair[0] for pair in data.image_pairs(arguments.source, arguments.target, "quality control")]
        provenance.write_run_file(
            result.qc_folder, "quality_control", {"model": arguments.model}, inputs, environment.collect()
        )
        print(f"QC table: {result.table}")
    return 0
