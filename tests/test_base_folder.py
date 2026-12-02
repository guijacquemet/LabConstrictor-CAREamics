"""Section 1.3: the base folder of relative paths can be changed, is created and is remembered."""

from pathlib import Path

import pytest

from labconstrictor_careamics.notebook import forms, session, setup_steps


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(forms.Form, "show", lambda self: self)
    monkeypatch.setenv("LC_HOME", str(tmp_path / "lc_home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delitem(__import__("sys").modules, "google.colab", raising=False)


def test_the_default_is_the_app_folder_in_home(tmp_path):
    assert session.default_base_folder() == Path.home() / "LabConstrictor-CAREamics"


def test_a_chosen_folder_is_created_used_and_remembered(tmp_path):
    current = session.Session("n2v")
    chosen = tmp_path / "shared" / "my project"
    form = setup_steps.choose_base_folder(current)
    assert form.set(base_folder=str(chosen)).run(), form.output.outputs
    assert chosen.is_dir()
    assert current.base_folder == chosen
    assert current.path("data") == chosen / "data"
    assert session.Session("care").base_folder == chosen  # the next notebook starts there


@pytest.mark.parametrize("text", ["", "   ", "relative/folder"])
def test_an_empty_or_relative_folder_is_refused_with_a_sentence(text):
    current = session.Session("n2v")
    before = current.base_folder
    form = setup_steps.choose_base_folder(current)
    assert not form.set(base_folder=text).run()
    assert current.base_folder == before


def test_a_remembered_folder_that_is_not_absolute_is_ignored():
    target = session.remembered_base_folder_file()
    target.parent.mkdir(parents=True)
    target.write_text("not/absolute\n")
    assert session.default_base_folder() == Path.home() / "LabConstrictor-CAREamics"
