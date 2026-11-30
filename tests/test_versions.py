"""The version is the same everywhere it is written (MorphoBricks: they move together at a release)."""

import json
import re
from pathlib import Path

import yaml

import build_notebooks
import labconstrictor_careamics

ROOT = Path(__file__).resolve().parents[1]


def test_package_installer_notebooks_and_index_agree():
    construct = yaml.safe_load((ROOT / "construct.yaml").read_text())["version"]
    setup = re.search(r'version="([^"]+)"', (ROOT / "setup.py").read_text()).group(1)
    index = yaml.safe_load((ROOT / "notebooks" / "notebook_latest_versions.yaml").read_text())
    versions = {
        "labconstrictor_careamics.__version__": labconstrictor_careamics.__version__,
        "construct.yaml": str(construct),
        "setup.py": setup,
        "tools/build_notebooks.py": build_notebooks.VERSION,
    }
    for nb in build_notebooks.NOTEBOOKS:
        cell = "".join(json.loads(nb.path.read_text())["cells"][0]["source"])
        versions[f"{nb.name} current_version"] = re.search(r'current_version = "([^"]+)"', cell).group(1)
        versions[f"index {nb.name}"] = index[nb.folder][nb.name]
        assert f"LabConstrictor-CAREamics v{labconstrictor_careamics.__version__}**" in nb.path.read_text()
    assert len(set(versions.values())) == 1, versions
