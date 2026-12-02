"""Training patches, as Noise2Void 2D 1.16.2 and CARE 2D 1.15.3 make them (cell 26). Pure: no I/O.

Noise2Void: every image is cut into non-overlapping square tiles (n2v's ``N2V_DataGenerator``); with augmentation each
tile also gives its 3 rotations and their mirror images (8 patches per tile). CARE: ``number_of_patches`` random patch
pairs per image pair, drawn uniformly (csbdeep's ``create_patches`` with ``patch_filter=None``, as CARE 2D 1.15.3).

Difference from upstream: patches are split into training and validation **before** augmentation (1.16.2 split the
augmented list, so rotated copies of a validation tile were trained on) and with a seeded generator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from labconstrictor_careamics.config import validation_count


@dataclass(frozen=True)
class PatchSplit:
    """Training and validation patches (``(N, Y, X)`` float32); targets are ``None`` for Noise2Void.

    ``train_tiles`` is the number of training tiles before Noise2Void's eight-fold augmentation (``None`` without it).
    """

    x_train: np.ndarray
    x_val: np.ndarray
    y_train: np.ndarray | None = None
    y_val: np.ndarray | None = None
    train_tiles: int | None = None

    @property
    def n_patches(self) -> int:
        """Return the number of training and validation patches."""
        return len(self.x_train) + len(self.x_val)

    def describe(self) -> str:
        """Return the patch counts as section 4.1 prints them, with the validation share before augmentation."""
        line = f"Number of patches: {self.n_patches} — training: {len(self.x_train)}, validation: {len(self.x_val)}"
        if self.train_tiles is None:
            return line
        tiles = self.train_tiles + len(self.x_val)
        share = 100 * len(self.x_val) / tiles
        return (
            f"{line} ({tiles} tiles: {self.train_tiles} for training, rotated and flipped 8× into "
            f"{len(self.x_train)} patches; {len(self.x_val)} ({share:.1f} %) for validation, not augmented)"
        )


def planes(image: np.ndarray) -> list[np.ndarray]:
    """Return the 2D planes of an image: itself when it is 2D, else every plane of the first axis.

    Raises
    ------
    ValueError
        If the image is not 2D or a stack of 2D planes.
    """
    if image.ndim == 2:
        return [image]
    if image.ndim == 3:
        return [image[index] for index in range(image.shape[0])]
    raise ValueError(f"expected a 2D image or a stack of 2D images, got an array of shape {image.shape}")


def tile(image: np.ndarray, size: int) -> np.ndarray:
    """Return the non-overlapping ``size × size`` tiles of a 2D image, row by row (n2v's ``__extract_patches__``)."""
    rows, columns = image.shape[0] // size, image.shape[1] // size
    tiles = [image[y * size : (y + 1) * size, x * size : (x + 1) * size] for y in range(rows) for x in range(columns)]
    return np.stack(tiles).astype(np.float32) if tiles else np.zeros((0, size, size), np.float32)


def eight_fold(patches: np.ndarray) -> np.ndarray:
    """Return the patches, their 90°, 180° and 270° rotations and the mirror images of all four (n2v, 8×)."""
    rotations = np.concatenate([np.rot90(patches, turn, axes=(1, 2)) for turn in range(4)])
    return np.concatenate([rotations, np.flip(rotations, axis=-2)])


def n2v_patches(
    images: list[np.ndarray], size: int, augment: bool, percentage_validation: float, seed: int
) -> PatchSplit:
    """Return the Noise2Void training and validation patches of *images* (2D images or stacks).

    Raises
    ------
    ValueError
        If the images give fewer than two tiles of *size*.
    """
    tiles = np.concatenate([tile(plane, size) for image in images for plane in planes(image)])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tiles))
    n_val = validation_count(len(tiles), percentage_validation)
    x_val, x_train = tiles[order[:n_val]], tiles[order[n_val:]]
    train_tiles = len(x_train) if augment else None
    if augment:
        x_train = eight_fold(x_train)
        x_train = x_train[rng.permutation(len(x_train))]
    return PatchSplit(np.ascontiguousarray(x_train), np.ascontiguousarray(x_val), train_tiles=train_tiles)


def random_pairs(
    source: np.ndarray, target: np.ndarray, size: int, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return *count* random ``size × size`` patch pairs of one 2D image pair, positions drawn uniformly.

    As csbdeep's ``sample_patches_from_multiple_stacks`` without a patch filter: patch centres are drawn among every
    position where the patch fits, with replacement only when there are fewer positions than *count*.

    Raises
    ------
    ValueError
        If the images differ in shape or are smaller than *size*.
    """
    if source.shape != target.shape:
        raise ValueError(f"source and target images differ in shape: {source.shape} and {target.shape}")
    if min(source.shape) < size:
        raise ValueError(f"the images ({source.shape}) are smaller than the patch size {size}")
    half = size // 2
    border = np.zeros(source.shape, bool)
    border[half : source.shape[0] - (size - half) + 1, half : source.shape[1] - (size - half) + 1] = True
    ys, xs = np.nonzero(border)
    chosen = rng.choice(len(ys), count, replace=len(ys) < count)
    starts = [(ys[index] - half, xs[index] - half) for index in chosen]
    x = np.stack([source[y : y + size, x0 : x0 + size] for y, x0 in starts]).astype(np.float32)
    y = np.stack([target[y : y + size, x0 : x0 + size] for y, x0 in starts]).astype(np.float32)
    return x, y


def care_patches(
    pairs: list[tuple[np.ndarray, np.ndarray]], size: int, count: int, percentage_validation: float, seed: int
) -> PatchSplit:
    """Return the CARE training and validation patch pairs: *count* per image pair, shuffled, then split."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for source, target in pairs:
        for source_plane, target_plane in zip(planes(source), planes(target), strict=True):
            x, y = random_pairs(source_plane, target_plane, size, count, rng)
            xs.append(x)
            ys.append(y)
    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    order = rng.permutation(len(x_all))
    n_val = validation_count(len(x_all), percentage_validation)
    val, train = order[:n_val], order[n_val:]
    return PatchSplit(x_all[train], x_all[val], y_all[train], y_all[val])


def step_order(n_patches: int, batch_size: int, steps: int, seed: int) -> np.ndarray:
    """Return the patch order giving at least *steps* batches per epoch: shuffled copies of the patches, repeated.

    CAREamics uses each patch once per epoch and can only shorten an epoch; n2v and csbdeep cycled through the patches
    when ``number_of_steps × batch_size`` exceeded them, so the patches are repeated to keep that meaning.
    """
    rng = np.random.default_rng(seed)
    copies = max(1, -(-steps * batch_size // n_patches))
    return np.concatenate([rng.permutation(n_patches) for _ in range(copies)])
