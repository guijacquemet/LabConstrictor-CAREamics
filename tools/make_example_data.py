"""Make ``example_data/``: small subsets of the lab's ZeroCostDL4Mic datasets on Zenodo (CC-BY 4.0).

Usage: ``python tools/make_example_data.py <folder with the unzipped Zenodo archives>``. Noise2Void 2D
(10.5281/zenodo.3713315): the training image and two test images, unchanged. CARE 2D (10.5281/zenodo.3713330): the
256 × 256 centre crops of four training pairs and one test pair (the full images are 1024 × 1024, 179 MB in all).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import tifffile

ROOT = Path(__file__).resolve().parents[1]
N2V_FILES = {
    "Training": ["FA - 0488 Evolve.tif"],
    "Test - Images": ["FA - 1488 Evolve.tif", "FA - 2488 Evolve.tif"],
}
CARE_FOLDERS = {
    "Training - Low SNR images": ["01.tif", "02.tif", "03.tif", "04.tif"],
    "Training - High SNR images": ["01.tif", "02.tif", "03.tif", "04.tif"],
    "Test - Low SNR images": ["23.tif"],
    "Test - High SNR images": ["23.tif"],
}
CROP = 256


def main(unzipped: Path) -> None:
    """Write the two subsets into ``example_data/``."""
    target = ROOT / "example_data"
    for folder, names in N2V_FILES.items():
        (target / "Noise2Void (2D)" / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(unzipped / "Noise2Void (2D)" / folder / name, target / "Noise2Void (2D)" / folder / name)
    for folder, names in CARE_FOLDERS.items():
        (target / "CARE (2D)" / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            image = tifffile.imread(unzipped / "CARE (2D)" / folder / name)
            top, left = (image.shape[0] - CROP) // 2, (image.shape[1] - CROP) // 2
            tifffile.imwrite(target / "CARE (2D)" / folder / name, image[top : top + CROP, left : left + CROP])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
