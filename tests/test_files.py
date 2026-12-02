import os

import numpy as np
import pytest
import tifffile

from labconstrictor_careamics import data, history, provenance
from labconstrictor_careamics.environment import EnvironmentInfo


def test_image_files_are_tiffs_only_sorted(tmp_path):
    for name in ("b.tif", "a.TIFF", "notes.txt", ".hidden.tif"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub.tif").mkdir()
    assert [p.name for p in data.image_files(tmp_path)] == ["a.TIFF", "b.tif"]


def test_image_files_refuse_empty_or_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.image_files(tmp_path)
    with pytest.raises(FileNotFoundError):
        data.image_files(tmp_path / "missing")
    with pytest.raises(ValueError):
        data.image_files(type(tmp_path)(""))


def test_pairs_need_the_same_names(pair_folders):
    sources, targets = pair_folders
    assert len(data.image_pairs(sources, targets)) == 3
    (targets / "img_0.tif").rename(targets / "other.tif")
    with pytest.raises(ValueError, match="without a target"):
        data.image_pairs(sources, targets)


def test_write_tiff_round_trip_imagej(tmp_path):
    image = np.random.default_rng(0).normal(size=(3, 16, 16))
    path = data.write_tiff(tmp_path / "out" / "x.tif", image)
    with tifffile.TiffFile(path) as tif:
        assert tif.is_imagej
        np.testing.assert_allclose(tif.asarray(), image.astype(np.float32))
    assert [p.name for p in path.parent.iterdir()] == ["x.tif"]


def test_read_image_refuses_rgb(tmp_path):
    tifffile.imwrite(tmp_path / "rgb.tif", np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="RGB"):
        data.read_image(tmp_path / "rgb.tif")


def test_separate_folders(tmp_path):
    with pytest.raises(ValueError):
        data.check_separate_folders(tmp_path, tmp_path / "results")
    data.check_separate_folders(tmp_path / "a", tmp_path / "b")


def test_history_round_trip_and_learning_rate(tmp_path):
    record = history.History([3.0, 2.0, 1.5], [3.5, 1.0, 2.0], [0.4, 0.2, 0.1])
    path = history.write_history(tmp_path, record)
    assert path.read_text().splitlines()[0] == "loss,val_loss,learning rate"
    assert history.read_history(tmp_path) == record
    assert history.recovered_learning_rate(tmp_path, "last", 9.0)[0] == 0.1
    assert history.recovered_learning_rate(tmp_path, "best", 9.0)[0] == 0.2
    assert history.recovered_learning_rate(tmp_path / "none", "best", 9.0)[0] == 9.0


def test_upstream_history_with_lr_column_is_read(tmp_path):
    (tmp_path / "Quality Control").mkdir()
    (tmp_path / "Quality Control" / "training_evaluation.csv").write_text("loss,val_loss,lr\n1,2,0.3\n")
    assert history.read_history(tmp_path).learning_rate == [0.3]


def test_run_file(tmp_path):
    source = tmp_path / "in.tif"
    source.write_bytes(b"abc")
    environment = EnvironmentInfo({"careamics": "0.3.5"}, "Linux x86_64", "CPU")
    provenance.write_run_file(tmp_path / "out", "predict", {"a": tmp_path}, [source], environment)
    record = provenance.read_run_file(tmp_path / "out")
    assert record["inputs"][0]["file"] == "in.tif" and record["environment"]["device"] == "CPU"


def test_the_installer_ships_every_example_file():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    construct = yaml.safe_load((root / "construct.yaml").read_text())
    shipped = {key for item in construct["extra_files"] for key in item}
    on_disk = {str(path.relative_to(root)) for path in (root / "example_data").rglob("*") if path.is_file()}
    assert on_disk <= shipped


def test_shipped_example_data_is_found(tmp_path):
    from labconstrictor_careamics import datasets

    for algorithm in ("n2v", "care"):
        folder = datasets.get_example_data(algorithm, tmp_path)
        dataset = datasets.DATASETS[algorithm]
        assert data.image_files(folder / dataset.training_source)
        assert data.image_files(folder / dataset.qc_source)


def test_reports_accept_any_characters(tmp_path):
    from labconstrictor_careamics import report

    folder = tmp_path / "Łukasz_模型"
    folder.mkdir()
    environment = EnvironmentInfo({"careamics": "0.3.5"}, "Linux x86_64", "CPU")
    training = report.TrainingReport(
        "care",
        folder,
        "0.0.1",
        (("number_of_epochs", 1), ("batch_size", 2)),
        10,
        (64, 64),
        32,
        "none",
        (("Training_source", folder),),
        False,
        environment,
    )
    assert report.write_training_report(training, "modèle_Ł").is_file()
    rows = [{"image #": "Ł.tif", "value": 0.5}]
    assert report.write_qc_report("n2v", folder, "Ł", rows, (folder / "none.png", folder / "none.png")).is_file()


def test_the_app_manifest_matches_the_schema():
    """What the template's "Check labconstrictor-app.yaml" workflow checks (it failed on 7 categories)."""
    import json
    from pathlib import Path

    import jsonschema
    import yaml

    root = Path(__file__).resolve().parents[1]
    schema = json.loads((root / ".tools" / "schema" / "labconstrictor-app.schema.json").read_text())
    jsonschema.validate(yaml.safe_load((root / "labconstrictor-app.yaml").read_text()), schema)


@pytest.mark.skipif(not hasattr(os, "umask") or os.name == "nt", reason="POSIX file modes")
def test_results_get_the_mode_of_a_new_file_not_owner_only(tmp_path):
    # tempfile.mkstemp makes owner-only files; a shared lab folder needs the usual mode (0o644 with umask 022).
    previous = os.umask(0o022)
    try:
        written = [
            data.write_tiff(tmp_path / "a.tif", np.zeros((4, 4), np.float32)),
            data.write_table(tmp_path / "t.csv", ("x",), [{"x": 1}]),
            data.atomic_write(tmp_path / "b.txt", lambda path: path.write_text("b")),
            history.write_history(tmp_path, history.History([1.0], [1.0], [0.1])),
            provenance.write_json(tmp_path / "r.json", {"a": 1}),
        ]
    finally:
        os.umask(previous)
    assert {oct(path.stat().st_mode & 0o777) for path in written} == {oct(0o644)}


def test_the_umask_is_read_without_being_changed(monkeypatch):
    # Setting the umask to read it would give a file another thread creates meanwhile the wrong mode.
    calls = []
    monkeypatch.setattr(os, "umask", lambda mask: calls.append(mask) or 0o022)
    assert data._umask() in (0o022, data._UMASK_AT_IMPORT)
    assert calls == []
