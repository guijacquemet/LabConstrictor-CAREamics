from dataclasses import replace

import pytest

from labconstrictor_careamics import config


def test_defaults_are_the_upstream_ones():
    n2v, care = config.N2VSettings(), config.CARESettings()
    assert (n2v.number_of_epochs, n2v.patch_size, n2v.batch_size, n2v.percentage_validation) == (100, 64, 128, 10)
    assert n2v.initial_learning_rate == 0.0004 and n2v.number_of_steps == 0
    assert (care.number_of_epochs, care.patch_size, care.number_of_patches, care.batch_size) == (100, 64, 50, 16)
    assert care.initial_learning_rate == 0.0004
    augmentation = config.CAREAugmentation()
    assert augmentation.multiply_dataset_by == 4 and not augmentation.use_data_augmentation


def test_default_advanced_parameters_replace_the_custom_ones():
    custom = config.N2VSettings(batch_size=4, number_of_steps=7, percentage_validation=20, initial_learning_rate=0.1)
    assert config.n2v_with_defaults(custom).batch_size == 128
    assert config.n2v_with_defaults(replace(custom, use_default_advanced_parameters=False)).batch_size == 4
    care = config.care_with_defaults(config.CARESettings(batch_size=2, number_of_steps=3))
    assert (care.batch_size, care.number_of_steps) == (16, 0)


def test_default_augmentation_depends_on_the_factor():
    small = config.default_augmentation(config.CAREAugmentation(multiply_dataset_by=4))
    assert (small.rotate_90_degrees, small.random_zoom, small.max_image_shear) == (0.5, 0.0, 10)
    medium = config.default_augmentation(config.CAREAugmentation(multiply_dataset_by=10))
    assert (medium.random_zoom, medium.random_distortion, medium.image_shear, medium.max_image_shear) == (
        0.1,
        0.5,
        0.2,
        5,
    )
    large = config.default_augmentation(config.CAREAugmentation(multiply_dataset_by=30))
    assert (large.random_zoom, large.random_zoom_magnification, large.max_image_shear) == (0.5, 0.8, 20)
    kept = config.CAREAugmentation(use_default_augmentation_parameters=False, flip_top_bottom=0.3)
    assert config.default_augmentation(kept) == kept


@pytest.mark.parametrize(
    ("requested", "shape", "expected"),
    [(64, (512, 512), 64), (70, (512, 512), 64), (600, (300, 400), 296), (20, (512, 512), 16)],
)
def test_patch_size_is_a_multiple_of_8_within_the_image(requested, shape, expected):
    assert config.decide_patch_size(requested, shape).patch_size == expected


def test_patch_size_fixes_the_upstream_rounding_bug():
    # Upstream: (int(70 / 8) - 1) * 8 == 56, eight pixels too few.
    assert (int(70 / 8) - 1) * 8 == 56
    decision = config.decide_patch_size(70, (512, 512))
    assert decision.patch_size == 64 and decision.notes


def test_patch_size_refuses_tiny_images():
    with pytest.raises(ValueError, match="at least 16"):
        config.decide_patch_size(64, (10, 300))


def test_steps_per_epoch_are_automatic_when_zero():
    assert config.steps_per_epoch(1000, 128, 0) == 1000 // 128 + 1
    assert config.steps_per_epoch(1000, 128, 5) == 5


def test_validation_count():
    assert config.validation_count(100, 10) == 10
    assert config.validation_count(5, 10) == 1
    with pytest.raises(ValueError):
        config.validation_count(1, 10)
    with pytest.raises(ValueError):
        config.validation_count(100, 0)
