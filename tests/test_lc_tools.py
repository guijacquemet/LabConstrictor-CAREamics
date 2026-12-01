"""The Fiji / napari tools (labconstrictor_careamics_lc_tools), run through the real LabConstrictor-Tools worker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def _tools(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [
        sys.executable,
        "-m",
        "labconstrictor_tools",
        *arguments,
        "--module",
        "labconstrictor_careamics_lc_tools",
    ]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=environment, timeout=1500)


def test_declarations_and_hosts_are_valid():
    result = _tools("check", "--pythonpath", "src", "--app-manifest", "labconstrictor-app.yaml")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "9 tool(s)" in result.stdout
    assert "hosts (labconstrictor-app.yaml): notebook, napari, fiji" in result.stdout
    assert "warning" not in result.stdout.lower()


def test_every_tool_case_passes():
    result = _tools("test", "--pythonpath", "src", "--cases", "lc_tests/cases.json")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 failed" in result.stdout and "with no test case" not in result.stdout


def test_cancel_stops_a_long_training_and_keeps_the_weights(tmp_path):
    """Hosts kill a tool 3 s after Cancel; training stops within a batch and keeps what was saved."""
    fixtures = ROOT / "lc_tests" / "fixtures" / "care"
    inputs = {
        "training_source": str(fixtures / "low"),
        "training_target": str(fixtures / "high"),
        "model_folder": str(tmp_path),
        "model_name": "long",
        "number_of_epochs": 2000,
        "patch_size": 32,
        "number_of_patches": 8,
    }
    cases = [{"tool": "train_care", "inputs": inputs, "cancel_after_s": 15.0}]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    result = _tools(
        "test", "--pythonpath", str(ROOT / "src"), "--cases", str(tmp_path / "cases.json"), "--check-cancel"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "long" / "weights_best.ckpt").is_file()
    assert (tmp_path / "long" / "Quality Control" / "training_evaluation.csv").is_file()
    record = json.loads((tmp_path / "long" / "careamics_run.json").read_text())
    assert record["settings"]["stopped"] == "cancelled"


def test_cancel_stops_restoring_one_large_image(tmp_path):
    """One very large image is restored strip by strip, so Cancel stops it (it ran as one call before 0.0.2).

    Uses the model the cases of test_every_tool_case_passes train (fixtures/models/n2v_case).
    """
    import numpy as np
    import tifffile

    model_folder = ROOT / "lc_tests" / "fixtures" / "models" / "n2v_case"
    assert (model_folder / "weights_best.ckpt").is_file(), "run test_every_tool_case_passes first"
    tifffile.imwrite(tmp_path / "big.tif", np.random.default_rng(0).normal(100, 10, (12000, 1500)).astype(np.float32))
    inputs = {"image": str(tmp_path / "big.tif"), "model_folder": str(model_folder)}
    (tmp_path / "cases.json").write_text(
        json.dumps([{"tool": "restore_image", "inputs": inputs, "cancel_after_s": 8.0}])
    )
    result = _tools(
        "test", "--pythonpath", str(ROOT / "src"), "--cases", str(tmp_path / "cases.json"), "--check-cancel"
    )
    assert result.returncode == 0, result.stdout + result.stderr
