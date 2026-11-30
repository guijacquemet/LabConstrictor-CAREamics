import numpy as np
import pytest

from labconstrictor_careamics import augment, config


def pairs(n=2, shape=(32, 48)):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        target = rng.uniform(0, 1, shape).astype(np.float32)
        out.append((target * 2, target))
    return out


def test_count_is_factor_times_images():
    settings = config.CAREAugmentation(use_data_augmentation=True, multiply_dataset_by=3)
    assert len(augment.augment_dataset(pairs(), settings, seed=0)) == 6


def test_zero_probabilities_copy_the_images():
    settings = config.CAREAugmentation(
        rotate_90_degrees=0, rotate_270_degrees=0, flip_left_right=0, flip_top_bottom=0, multiply_dataset_by=1
    )
    data = pairs(1)
    out = augment.augment_dataset(data, settings, seed=0)
    np.testing.assert_array_equal(out[0][0], data[0][0])


@pytest.mark.parametrize("operation", ["random_zoom", "random_distortion", "image_shear", "rotate_90_degrees"])
def test_source_and_target_get_the_same_transformation(operation):
    base = dict(
        rotate_90_degrees=0,
        rotate_270_degrees=0,
        flip_left_right=0,
        flip_top_bottom=0,
        random_zoom_magnification=0.5,
        max_image_shear=15,
        multiply_dataset_by=4,
    )
    base[operation] = 1.0
    settings = config.CAREAugmentation(**base)
    for source, target in augment.augment_dataset(pairs(), settings, seed=1):
        np.testing.assert_allclose(source, target * 2, rtol=1e-4, atol=1e-4)


def test_augmentation_is_reproducible():
    settings = config.default_augmentation(config.CAREAugmentation(multiply_dataset_by=10))
    first = augment.augment_dataset(pairs(), settings, seed=5)
    second = augment.augment_dataset(pairs(), settings, seed=5)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a[0], b[0])


def test_refuses_nothing_to_augment():
    with pytest.raises(ValueError):
        augment.augment_dataset([], config.CAREAugmentation(), seed=0)
