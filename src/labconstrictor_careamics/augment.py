"""Data augmentation of CARE 2D section 3.2 (cell 21), without Augmentor. Pure: no I/O.

1.15.3 used Augmentor's pipeline: ``Multiply_dataset_by × number of images`` new image pairs, each from a randomly
chosen pair to which every operation is applied with its own probability, identically to source and target. The same
operations are implemented here with NumPy and scikit-image, from a seeded generator:

- rotate by 90° and by 270°, flip left-right and top-bottom;
- random zoom: crop a random part covering ``random_zoom_magnification`` of the area, resized back (Augmentor's
  ``zoom_random(percentage_area=...)``);
- random distortion: a smooth elastic deformation on a 4 × 4 grid, magnitude 8 pixels (``random_distortion``);
- shear: a random angle up to ``max_image_shear`` degrees (1.15.3 ignored that field and always used 20°).
"""

from __future__ import annotations

import numpy as np

from labconstrictor_careamics.config import CAREAugmentation

Pair = tuple[np.ndarray, np.ndarray]
DISTORTION_GRID = 4
DISTORTION_MAGNITUDE = 8.0


def _zoom(pair: Pair, area: float, rng: np.random.Generator) -> Pair:
    """Return a random crop covering *area* (0–1) of the image, resized to the original shape."""
    from skimage.transform import resize

    if not 0 < area < 1:
        return pair
    height, width = pair[0].shape
    side = np.sqrt(area)
    crop_h, crop_w = max(1, round(height * side)), max(1, round(width * side))
    top, left = rng.integers(0, height - crop_h + 1), rng.integers(0, width - crop_w + 1)
    return tuple(  # type: ignore[return-value]
        resize(image[top : top + crop_h, left : left + crop_w], (height, width), order=1, preserve_range=True)
        for image in pair
    )


def _warp(pair: Pair, rows: np.ndarray, columns: np.ndarray) -> Pair:
    """Return both images sampled at the coordinates (*rows*, *columns*), bilinear, edges reflected."""
    from skimage.transform import warp

    return tuple(  # type: ignore[return-value]
        warp(image.astype(np.float32), np.array([rows, columns]), order=1, mode="reflect", preserve_range=True)
        for image in pair
    )


def _distort(pair: Pair, rng: np.random.Generator) -> Pair:
    """Return both images deformed by the same smooth random displacement (4 × 4 grid, up to 8 pixels)."""
    from skimage.transform import resize

    height, width = pair[0].shape
    grid = rng.uniform(-DISTORTION_MAGNITUDE, DISTORTION_MAGNITUDE, (2, DISTORTION_GRID, DISTORTION_GRID))
    dy = resize(grid[0], (height, width), order=3)
    dx = resize(grid[1], (height, width), order=3)
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    return _warp(pair, rows + dy, columns + dx)


def _shear(pair: Pair, max_degrees: float, rng: np.random.Generator) -> Pair:
    """Return both images sheared horizontally by the same random angle within ±*max_degrees*, about the centre."""
    angle = np.deg2rad(rng.uniform(-max_degrees, max_degrees))
    height, width = pair[0].shape
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    columns = columns + np.tan(angle) * (rows - (height - 1) / 2)
    return _warp(pair, rows, columns)


def augment_pair(pair: Pair, settings: CAREAugmentation, rng: np.random.Generator) -> Pair:
    """Return one augmented copy of a 2D image pair: each operation applied with its probability."""
    source, target = pair
    if rng.random() < settings.rotate_90_degrees:
        source, target = np.rot90(source, 1), np.rot90(target, 1)
    if rng.random() < settings.rotate_270_degrees:
        source, target = np.rot90(source, 3), np.rot90(target, 3)
    if rng.random() < settings.flip_left_right:
        source, target = np.fliplr(source), np.fliplr(target)
    if rng.random() < settings.flip_top_bottom:
        source, target = np.flipud(source), np.flipud(target)
    result: Pair = (np.ascontiguousarray(source, np.float32), np.ascontiguousarray(target, np.float32))
    if rng.random() < settings.random_zoom:
        result = _zoom(result, settings.random_zoom_magnification, rng)
    if rng.random() < settings.random_distortion:
        result = _distort(result, rng)
    if rng.random() < settings.image_shear:
        result = _shear(result, settings.max_image_shear, rng)
    return result[0].astype(np.float32), result[1].astype(np.float32)


def augment_dataset(pairs: list[Pair], settings: CAREAugmentation, seed: int) -> list[Pair]:
    """Return ``Multiply_dataset_by × len(pairs)`` augmented pairs, each from a randomly chosen pair (Augmentor).

    Raises
    ------
    ValueError
        If there is no pair or the factor is below 1.
    """
    if not pairs:
        raise ValueError("there is no image pair to augment")
    if settings.multiply_dataset_by < 1:
        raise ValueError("Multiply_dataset_by must be at least 1")
    rng = np.random.default_rng(seed)
    count = len(pairs) * settings.multiply_dataset_by
    return [augment_pair(pairs[rng.integers(len(pairs))], settings, rng) for _ in range(count)]
