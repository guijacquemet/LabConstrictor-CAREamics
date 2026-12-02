"""The notebooks, the CI environment and the installer agree on versions."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*/requirements.yaml"))
PYTORCH_INDEX_PACKAGES = {"numpy", "pillow", "requests", "torchmetrics", "lightning-utilities", "xarray", "tqdm"}
"""Hosted by the PyTorch CUDA index too: a pin makes the template's GPU lock fail (docs/plan.md, risk 2)."""


def pins(lines):
    found = {}
    for line in lines:
        match = re.match(r"\s*([A-Za-z0-9_.\-\[\]]+)==([^\s;#]+)", line)
        if match:
            found[match.group(1).lower()] = match.group(2)
    return found


def notebook_pins(path):
    return pins(yaml.safe_load(path.read_text())["dependencies"])


def test_both_notebooks_pin_the_same_versions_and_python():
    assert len(NOTEBOOKS) == 2
    first, second = (yaml.safe_load(path.read_text()) for path in NOTEBOOKS)
    assert first["python_version"] == second["python_version"] == "3.12"
    assert notebook_pins(NOTEBOOKS[0]) == notebook_pins(NOTEBOOKS[1])


def test_every_dependency_is_an_exact_pin_not_hosted_by_the_pytorch_index():
    for path in NOTEBOOKS:
        dependencies = yaml.safe_load(path.read_text())["dependencies"]
        assert all("==" in dependency for dependency in dependencies)
        assert not PYTORCH_INDEX_PACKAGES & set(notebook_pins(path))


def test_ci_installs_the_notebook_pins():
    ci = pins((ROOT / "tests" / "requirements.txt").read_text().splitlines())
    for name, version in notebook_pins(NOTEBOOKS[0]).items():
        assert ci.get(name) == version, name


def test_ci_tools_bridge_matches_the_installer():
    installer = (ROOT / "app" / "bash_bat_scripts" / "post_install.sh").read_text()
    pin = re.search(r'LC_TOOLS_PIN="([^"]+)"', installer).group(1)
    assert f"tags/{pin}.zip" in (ROOT / "tests" / "requirements.txt").read_text()


def test_the_installer_skips_menuinst_2_5_2():
    # menuinst 2.5.2 writes `Icon={_escape_desktop_string(...)}` unrendered into the Linux menu entry (no icon);
    # fixed by conda/menuinst#535, which no release had on 2026-12-02.
    dependencies = yaml.safe_load((ROOT / "environment.yaml").read_text())["dependencies"]
    menuinst = [d for d in dependencies if isinstance(d, str) and d.startswith("menuinst")]
    assert menuinst == ["menuinst>=2,!=2.5.2"]
