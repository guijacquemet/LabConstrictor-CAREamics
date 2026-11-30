import pytest

from labconstrictor_careamics import cli


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for command in ("train-n2v", "train-care", "predict", "qc"):
        assert command in out


@pytest.mark.slow
def test_train_then_predict(pair_folders, tmp_path, capsys):
    sources, targets = pair_folders
    folder = tmp_path / "model"
    arguments = ["train-care", "--source", str(sources), "--target", str(targets), "--model-folder", str(folder)]
    cli.main([*arguments, "--epochs", "1", "--patch-size", "32", "--patches", "4", "--accelerator", "cpu"])
    assert (folder / "weights_best.ckpt").is_file() and (folder / "model_BMZ.zip").is_file()
    cli.main(["predict", "--model", str(folder), "--data", str(sources), "--results", str(tmp_path / "out")])
    assert "3 image(s) restored" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists"):
        cli.main([*arguments, "--epochs", "1"])
