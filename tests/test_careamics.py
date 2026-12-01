"""Training, prediction, QC and export with the real CAREamics on CPU (small synthetic data, a few epochs)."""

import numpy as np
import pytest
import tifffile

from labconstrictor_careamics import config, history, model, predict, qc, train

pytestmark = pytest.mark.slow


def network(name, data, batch, epochs=2):
    return model.Network(name, data.patch_size, batch, epochs, data.steps, 0.0004, 1, "cpu")


@pytest.fixture(scope="module")
def n2v_model(tmp_path_factory):
    from conftest import clean_image, noisy

    root = tmp_path_factory.mktemp("n2v")
    (root / "images").mkdir()
    for index in range(2):
        tifffile.imwrite(root / "images" / f"im{index}.tif", noisy(clean_image(index, (128, 128)), index))
    settings = config.N2VSettings(patch_size=32, use_default_advanced_parameters=False, batch_size=16)
    data = train.prepare_n2v(root / "images", settings, augmentation=True)
    epochs = []
    hooks = train.Hooks(on_epoch=lambda epoch, logs: epochs.append((epoch, logs)))
    careamist = train.build(data, root / "model", network("n2v", data, 16), settings, hooks)
    result = train.train(careamist, data, root / "model", 16, seed=1)
    return root, data, result, careamist, epochs


@pytest.fixture(scope="module")
def care_model(tmp_path_factory):
    from conftest import clean_image, noisy

    root = tmp_path_factory.mktemp("care")
    for folder in ("low", "high", "qc_low", "qc_high"):
        (root / folder).mkdir()
    for index in range(3):
        clean = clean_image(index)
        tifffile.imwrite(root / "low" / f"im{index}.tif", noisy(clean, index))
        tifffile.imwrite(root / "high" / f"im{index}.tif", clean)
    clean = clean_image(9)
    tifffile.imwrite(root / "qc_low" / "q.tif", noisy(clean, 9))
    tifffile.imwrite(root / "qc_high" / "q.tif", clean)
    settings = config.CARESettings(
        patch_size=32, number_of_patches=8, use_default_advanced_parameters=False, batch_size=8, number_of_steps=5
    )
    augmentation = config.default_augmentation(
        config.CAREAugmentation(use_data_augmentation=True, multiply_dataset_by=2)
    )
    data = train.prepare_care(root / "low", root / "high", settings, augmentation)
    careamist = train.build(data, root / "model", network("care", data, 8, epochs=3), settings, train.Hooks())
    result = train.train(careamist, data, root / "model", 8, seed=1)
    return root, data, result, careamist


def test_n2v_model_folder(n2v_model):
    root, data, result, _, epochs = n2v_model
    folder = root / "model"
    for name in ("weights_best.ckpt", "weights_last.ckpt", "careamics.yaml"):
        assert (folder / name).is_file()
    assert history.read_history(folder).loss == result.history.loss
    assert len(result.history.loss) == 2 and [epoch for epoch, _ in epochs] == [0, 1]
    assert "val_loss" in epochs[-1][1]
    assert data.split.x_train.shape[1:] == (32, 32)


def test_care_trains_every_epoch_without_early_stopping(care_model):
    _, data, result, careamist = care_model
    from lightning.pytorch.callbacks import EarlyStopping

    assert not any(isinstance(callback, EarlyStopping) for callback in careamist.trainer.callbacks)
    assert len(result.history.loss) == 3
    assert data.steps == 5 and careamist.trainer.num_training_batches == 5


def test_n2v_predicts_images_and_stacks(n2v_model, tmp_path):
    root, *_ = n2v_model
    loaded = model.load(root / "model", "best")
    assert model.algorithm(loaded) == "n2v"
    image = tifffile.imread(root / "images" / "im0.tif")
    assert predict.predict_image(loaded, image).shape == image.shape
    stack = np.stack([image, image])
    progress = []
    out = predict.predict_image(loaded, stack, predict.Hooks(progress=lambda f, m: progress.append(m)))
    assert out.shape == stack.shape and len(progress) == 2


def test_predict_folder_refuses_wrong_data_type(n2v_model, tmp_path):
    root, *_ = n2v_model
    loaded = model.load(root / "model", "last")
    written = predict.predict_folder(loaded, root / "images", tmp_path / "out", "Single_Images")
    assert [p.name for p in written] == ["im0.tif", "im1.tif"]
    with pytest.raises(ValueError, match="Single_Images"):
        predict.predict_folder(loaded, root / "images", tmp_path / "out2", "Stacks")


def test_large_planes_are_tiled(n2v_model):
    root, *_ = n2v_model
    loaded = model.load(root / "model")
    big = np.random.default_rng(0).normal(100, 10, (600, 520)).astype(np.float32)
    assert predict.predict_plane(loaded, big).shape == big.shape


def test_care_qc_writes_upstream_files(care_model):
    root, _, _, _ = care_model
    loaded = model.load(root / "model")
    out = qc.qc_folder(root / "model")
    result = qc.run_qc(loaded, root / "qc_low", root / "qc_high", out, "care")
    assert result.table.name == "QC_metrics_care.csv"
    assert (out / "Prediction" / "q.tif").is_file()
    for prefix in qc.MAP_PREFIXES:
        assert (out / f"{prefix}q.tif").is_file()
    assert result.rows[0]["image #"] == "q.tif"


def test_bmz_export_and_reload_care_from_zip(care_model):
    """CAREamics 0.3.5 cannot predict with a CARE model read from a zip; model.load works around it."""
    root, data, _, careamist = care_model
    zip_path = train.export_bmz(careamist, root / "model", "care test", data.split.x_val[0], "test")
    assert zip_path.name == "care test_BMZ.zip"
    image = tifffile.imread(root / "low" / "im0.tif")
    from_zip = predict.predict_plane(model.load(zip_path), image)
    from_folder = predict.predict_plane(model.load(root / "model", "best"), image)
    np.testing.assert_allclose(from_zip, from_folder, rtol=1e-4, atol=1e-3)


def test_transfer_weights_checks_the_algorithm(n2v_model, care_model):
    n2v_root, *_, n2v_careamist, _ = n2v_model
    care_root, _, _, care_careamist = care_model
    model.transfer_weights(care_careamist, care_root / "model", "last")
    with pytest.raises(ValueError, match="n2v model"):
        model.transfer_weights(care_careamist, n2v_root / "model", "best")


def test_tensorflow_models_are_refused_with_a_message(tmp_path):
    (tmp_path / "weights_best.h5").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="TensorFlow"):
        model.weights_file(tmp_path)


@pytest.mark.parametrize("shape", [(37, 41), (301, 257), (513, 600)])
def test_any_image_size_is_predicted(n2v_model, care_model, shape):
    """Whole-image prediction refused sides that are not multiples of 2**depth (code audit H1); tiles pad them."""
    image = np.random.default_rng(0).normal(100, 10, shape).astype(np.float32)
    for root in (n2v_model[0], care_model[0]):
        assert predict.predict_plane(model.load(root / "model"), image).shape == shape


def test_overwrite_never_deletes_the_training_data(tmp_path):
    """A model folder equal to, inside or containing the data is refused before anything is deleted (audit H2)."""
    data_folder = tmp_path / "X" / "Training"
    data_folder.mkdir(parents=True)
    for folder in (data_folder, tmp_path / "X", data_folder / "models" / "m"):
        with pytest.raises(ValueError, match="overlaps"):
            train.check_model_folder(folder, [data_folder, None])
    train.check_model_folder(tmp_path / "models" / "m", [data_folder])


def test_short_model_names_export(care_model, tmp_path):
    """The BioImage Model Zoo needs names of 5 characters; 'abc' used to fail after training (notebook audit H3)."""
    root, data, _, careamist = care_model
    assert train.export_bmz(careamist, tmp_path, "abc", data.split.x_val[0], "test").is_file()


def test_large_planes_are_predicted_in_strips_that_agree(n2v_model):
    """Strips make Cancel possible on one huge image (hosts kill a tool 3 s after Cancel); they must not change it."""
    root, *_ = n2v_model
    loaded = model.load(root / "model")
    image = np.random.default_rng(3).normal(100, 10, (predict.STRIP * 2 + 500, 200)).astype(np.float32)
    events = []
    strips = predict.predict_plane(loaded, image, predict.Hooks(progress=lambda f, m: events.append(m)))
    whole = model.predict_array(loaded, image, predict.TILE, predict.OVERLAP)
    assert len(events) == 3 and strips.shape == image.shape
    np.testing.assert_allclose(strips, whole, rtol=1e-3, atol=1e-2)


def test_cancel_stops_between_strips(n2v_model):
    root, *_ = n2v_model
    loaded = model.load(root / "model")

    class Stop(Exception):
        pass

    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:
            raise Stop

    image = np.zeros((predict.STRIP * 3, 64), np.float32)
    with pytest.raises(Stop):
        predict.predict_plane(loaded, image, predict.Hooks(check_cancel=check))
    assert len(calls) == 2


def test_careamics_information_lines_are_silenced(n2v_model, caplog):
    """'Creating prediction output directory' printed in red under the QC cell of the notebook (0.0.2)."""
    import logging

    root, *_ = n2v_model
    model.load(root / "model")
    loggers = [
        lg
        for name, lg in logging.root.manager.loggerDict.items()
        if name.startswith("careamics") and isinstance(lg, logging.Logger)
    ]
    assert loggers and all(lg.getEffectiveLevel() >= logging.WARNING for lg in loggers)
    from careamics.dataset.normalization import (
        statistics,
    )  # imported by CAREamics at training time, logger "Statistics"
    from careamics.utils.logging import LOGGERS

    assert statistics.logger.getEffectiveLevel() >= logging.WARNING  # "Computed mean-std..." printed in 4.2 (0.0.2)
    assert all(logging.getLogger(name).getEffectiveLevel() >= logging.WARNING for name in LOGGERS)
