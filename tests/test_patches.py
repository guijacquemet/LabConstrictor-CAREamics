import numpy as np
import pytest

from labconstrictor_careamics import patches


def test_tiles_cover_the_image_without_overlap():
    image = np.arange(100 * 70, dtype=np.float32).reshape(100, 70)
    tiles = patches.tile(image, 32)
    assert tiles.shape == (3 * 2, 32, 32)
    np.testing.assert_array_equal(tiles[1], image[0:32, 32:64])


def test_eight_fold_gives_rotations_and_mirrors():
    patch = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    eight = patches.eight_fold(patch)
    assert eight.shape == (8, 4, 4)
    expected = [np.rot90(patch[0], k) for k in range(4)]
    expected += [np.flip(e, axis=0) for e in expected]
    np.testing.assert_array_equal(eight, np.stack(expected))


def test_n2v_validation_tiles_are_never_augmented_into_training():
    images = [np.random.default_rng(0).normal(size=(128, 128)).astype(np.float32)]
    split = patches.n2v_patches(images, 32, augment=True, percentage_validation=25, seed=1)
    assert len(split.x_val) == 4 and len(split.x_train) == 12 * 8
    training = {patches.eight_fold(t[None])[k].tobytes() for t in split.x_train for k in range(8)}
    for tile in split.x_val:
        assert not any(variant.tobytes() in training for variant in patches.eight_fold(tile[None]))


def test_n2v_patches_are_reproducible_and_use_stacks():
    stack = np.random.default_rng(0).normal(size=(2, 64, 64)).astype(np.float32)
    first = patches.n2v_patches([stack], 32, False, 25, seed=3)
    second = patches.n2v_patches([stack], 32, False, 25, seed=3)
    assert first.n_patches == 8
    np.testing.assert_array_equal(first.x_train, second.x_train)


def test_care_patches_count_split_and_alignment():
    rng = np.random.default_rng(0)
    target = rng.uniform(0, 10, (80, 80)).astype(np.float32)
    source = target + 5.0
    split = patches.care_patches([(source, target)] * 2, 16, 10, 10, seed=0)
    assert split.n_patches == 20 and len(split.x_val) == 2
    assert split.y_train is not None and split.y_train.shape == split.x_train.shape
    # Source and target patches come from the same positions.
    np.testing.assert_allclose(split.x_train - split.y_train, 5.0, atol=1e-5)
    np.testing.assert_allclose(split.x_val - split.y_val, 5.0, atol=1e-5)


def test_care_patches_are_uniform_as_upstream():
    """CARE 2D 1.15.3 passed patch_filter=None: background patches are kept, even an empty target trains."""
    zeros = np.zeros((64, 64), np.float32)
    x, y = patches.random_pairs(zeros, zeros, 16, 5, np.random.default_rng(0))
    assert x.shape == (5, 16, 16)
    target = np.zeros((200, 200), np.float32)
    target[:20, :20] = 1
    _, y = patches.random_pairs(target, target, 16, 200, np.random.default_rng(1))
    assert (y.max(axis=(1, 2)) == 0).mean() > 0.5


def test_care_patches_refuse_different_shapes():
    with pytest.raises(ValueError, match="differ in shape"):
        patches.random_pairs(np.ones((64, 64)), np.ones((64, 60)), 16, 5, np.random.default_rng(0))


def test_step_order_repeats_patches_for_more_steps():
    order = patches.step_order(10, 4, 6, seed=0)
    assert len(order) >= 24 and set(order) == set(range(10))
    assert len(patches.step_order(100, 4, 3, seed=0)) == 100


def test_planes_refuse_4d():
    with pytest.raises(ValueError):
        patches.planes(np.zeros((2, 2, 2, 2)))


def test_n2v_patch_counts_name_the_tiles_before_augmentation():
    # The example image: 512 × 512 with 64 × 64 tiles and 10 % validation printed "470 patches, 6 validation".
    split = patches.n2v_patches([np.zeros((512, 512), np.float32)], 64, True, 10, seed=42)
    assert (split.train_tiles, len(split.x_train), len(split.x_val)) == (58, 464, 6)
    assert "64 tiles: 58 for training" in split.describe() and "6 (9.4 %) for validation" in split.describe()
    plain = patches.n2v_patches([np.zeros((512, 512), np.float32)], 64, False, 10, seed=42)
    assert plain.train_tiles is None and plain.describe().endswith("training: 58, validation: 6")
