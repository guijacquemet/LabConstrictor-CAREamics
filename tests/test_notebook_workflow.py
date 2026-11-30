"""Every step of both notebooks, run headless on the shipped example data (1 epoch, CPU): the buttons work in order."""

import pytest

from labconstrictor_careamics import notebook
from labconstrictor_careamics.notebook import forms

pytestmark = pytest.mark.slow


def run(form, **values):
    assert form.set(**values).run(), form.output.outputs


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    monkeypatch.setattr(forms.Form, "show", lambda self: self)
    monkeypatch.setattr(notebook.training_steps, "show_figure", lambda figure: None)
    monkeypatch.setattr(notebook.evaluation_steps, "show_figure", lambda figure: None)
    monkeypatch.setattr(notebook.prediction_steps, "show_figure", lambda figure: None)


def common_steps(session, training, qc_source, qc_target, data_folder):
    run(notebook.data_augmentation(session))
    run(notebook.pretrained_weights(session))
    run(notebook.prepare_training(session))
    run(notebook.start_training(session))
    model_folder = session.model_folder
    assert (model_folder / "weights_best.ckpt").is_file()
    assert (model_folder / f"{model_folder.name}_BMZ.zip").is_file()
    assert (model_folder / f"{model_folder.name}_training_report.pdf").is_file()
    run(notebook.choose_qc_model(session))
    run(notebook.loss_curves(session))
    assert (model_folder / "Quality Control" / "lossCurvePlots.png").is_file()
    run(notebook.quality_control(session), Source_QC_folder=qc_source, Target_QC_folder=qc_target)
    assert (model_folder / "Quality Control" / f"QC_metrics_{model_folder.name}.csv").is_file()
    assert (model_folder / "Quality Control" / f"{model_folder.name}_QC_report.pdf").is_file()
    run(notebook.predictions(session), Data_folder=data_folder, Result_folder="results")
    assert any((session.base_folder / "results").iterdir())
    run(notebook.inspect_predictions(session))


def test_noise2void_notebook(tmp_path):
    session = notebook.load_dependencies("n2v")
    session.base_folder = tmp_path
    run(notebook.download_example_data(session))
    run(
        notebook.training_parameters(session),
        model_name="n2v_test",
        number_of_epochs=1,
        patch_size=64,
        Use_Default_Advanced_Parameters=False,
        batch_size=16,
        number_of_steps=3,
        accelerator="cpu",
    )
    test = "data/Noise2Void (2D)/Test - Images"
    common_steps(session, None, test, test, test)


def test_care_notebook(tmp_path):
    session = notebook.load_dependencies("care")
    session.base_folder = tmp_path
    run(notebook.download_example_data(session))
    run(
        notebook.training_parameters(session),
        model_name="care_test",
        number_of_epochs=1,
        patch_size=32,
        number_of_patches=4,
        Use_Default_Advanced_Parameters=False,
        batch_size=8,
        number_of_steps=2,
        accelerator="cpu",
    )
    folder = "data/CARE (2D)"
    common_steps(
        session,
        None,
        f"{folder}/Test - Low SNR images",
        f"{folder}/Test - High SNR images",
        f"{folder}/Test - Low SNR images",
    )
