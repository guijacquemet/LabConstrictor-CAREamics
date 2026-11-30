"""Shared fixtures: small synthetic noisy/clean image pairs in temporary folders."""

import numpy as np
import pytest
import tifffile


def clean_image(seed: int, shape=(96, 96)) -> np.ndarray:
    """Return a clean image of bright blobs (float32)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.zeros(shape, np.float32)
    for _ in range(8):
        cy, cx, r = rng.integers(8, shape[0] - 8), rng.integers(8, shape[1] - 8), rng.integers(4, 9)
        image += 200.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * r * r))
    return image + 100.0


def noisy(image: np.ndarray, seed: int) -> np.ndarray:
    return (image + np.random.default_rng(seed + 100).normal(0, 25, image.shape)).astype(np.float32)


@pytest.fixture
def pair_folders(tmp_path):
    """Return (sources, targets) folders with 3 noisy/clean pairs of 96 x 96."""
    sources, targets = tmp_path / "low", tmp_path / "high"
    sources.mkdir()
    targets.mkdir()
    for index in range(3):
        clean = clean_image(index)
        tifffile.imwrite(sources / f"img_{index}.tif", noisy(clean, index))
        tifffile.imwrite(targets / f"img_{index}.tif", clean)
    return sources, targets
