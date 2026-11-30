"""Training settings of the two notebooks, with the names and defaults of ZeroCostDL4Mic.

Noise2Void 2D 1.16.2 and CARE 2D 1.15.3, sections 3.1 and 3.2 (cells 18 and 21). Pure: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

PATCH_MULTIPLE = 8
"""Patch sizes are multiples of 8 (upstream rule; also what a depth-3 CAREamics U-Net needs)."""
MIN_PATCH_SIZE = 16
N2V_DEPTH = 2
"""U-Net depth of n2v 0.3.2's N2VConfig default, used by Noise2Void 2D 1.16.2."""
CARE_DEPTH = 3
"""``unet_n_depth=3`` of CARE 2D 1.15.3 (cell 26)."""
INITIAL_CHANNELS = 32
N2V_MASKED_PIXEL_PERCENTAGE = 0.198
"""``n2v_perc_pix=0.198`` of Noise2Void 2D 1.16.2 (cell 26), in percent as in CAREamics."""
N2V_ROI_SIZE = 11
"""``n2v_neighborhood_radius=5`` of 1.16.2: a window of 2 × 5 + 1 pixels."""
LR_FACTOR = 0.5
LR_PATIENCE = 10
"""ReduceLROnPlateau settings of n2v and csbdeep (factor 0.5, patience 10), kept for both notebooks."""
STRUCT_N2V_AXES = ("none", "horizontal", "vertical")
"""structN2V mask orientations offered for 2D images (CAREamics' ``struct_n2v_axes``)."""


@dataclass(frozen=True)
class N2VSettings:
    """Section 3.1 of Noise2Void 2D (cell 18), plus the N2V2 and structN2V options of CAREamics.

    ``number_of_steps`` 0 means automatic (one pass over the patches); 1.16.2 kept 0 steps when the default advanced
    parameters were off, which trained nothing.
    """

    number_of_epochs: int = 100
    patch_size: int = 64
    use_default_advanced_parameters: bool = True
    batch_size: int = 128
    number_of_steps: int = 0
    percentage_validation: int = 10
    initial_learning_rate: float = 0.0004
    use_n2v2: bool = False
    struct_n2v_axes: str = "none"
    struct_n2v_span: int = 5


@dataclass(frozen=True)
class CARESettings:
    """Section 3.1 of CARE 2D (cell 18): the defaults of the code (its text says 50 epochs and patch 128)."""

    number_of_epochs: int = 100
    patch_size: int = 64
    number_of_patches: int = 50
    use_default_advanced_parameters: bool = True
    batch_size: int = 16
    number_of_steps: int = 0
    percentage_validation: int = 10
    initial_learning_rate: float = 0.0004


@dataclass(frozen=True)
class CAREAugmentation:
    """Section 3.2 of CARE 2D (cell 21): probabilities of each transformation, 0 (never) to 1 (always)."""

    use_data_augmentation: bool = False
    multiply_dataset_by: int = 4
    use_default_augmentation_parameters: bool = True
    rotate_90_degrees: float = 1.0
    rotate_270_degrees: float = 1.0
    flip_left_right: float = 1.0
    flip_top_bottom: float = 0.8
    random_zoom: float = 0.0
    random_zoom_magnification: float = 0.0
    random_distortion: float = 0.0
    image_shear: float = 0.0
    max_image_shear: int = 1


def n2v_with_defaults(settings: N2VSettings) -> N2VSettings:
    """Return *settings* with 1.16.2's default advanced parameters when ``use_default_advanced_parameters`` is set."""
    if not settings.use_default_advanced_parameters:
        return settings
    defaults = N2VSettings()
    return replace(
        settings,
        batch_size=defaults.batch_size,
        number_of_steps=0,
        percentage_validation=defaults.percentage_validation,
        initial_learning_rate=defaults.initial_learning_rate,
    )


def care_with_defaults(settings: CARESettings) -> CARESettings:
    """Return *settings* with 1.15.3's default advanced parameters when ``use_default_advanced_parameters`` is set."""
    if not settings.use_default_advanced_parameters:
        return settings
    defaults = CARESettings()
    return replace(
        settings,
        batch_size=defaults.batch_size,
        number_of_steps=0,
        percentage_validation=defaults.percentage_validation,
        initial_learning_rate=defaults.initial_learning_rate,
    )


def default_augmentation(settings: CAREAugmentation) -> CAREAugmentation:
    """Return the augmentation of 1.15.3's ``Use_Default_Augmentation_Parameters`` (cell 21), by dataset factor."""
    if not settings.use_default_augmentation_parameters:
        return settings
    factor = settings.multiply_dataset_by
    zoom, magnification, distortion, shear, max_shear = 0.0, 0.9, 0.0, 0.0, 10
    if factor > 25:
        zoom, magnification, distortion, shear, max_shear = 0.5, 0.8, 0.5, 0.5, 20
    elif factor > 5:
        zoom, magnification, distortion, shear, max_shear = 0.1, 0.9, 0.5, 0.2, 5
    return replace(
        settings,
        rotate_90_degrees=0.5,
        rotate_270_degrees=0.5,
        flip_left_right=0.5,
        flip_top_bottom=0.5,
        random_zoom=zoom,
        random_zoom_magnification=magnification,
        random_distortion=distortion,
        image_shear=shear,
        max_image_shear=max_shear,
    )


@dataclass(frozen=True)
class PatchDecision:
    """The patch size used for training and the messages explaining any change."""

    patch_size: int
    notes: tuple[str, ...]


def decide_patch_size(requested: int, image_shape: tuple[int, ...]) -> PatchDecision:
    """Return the patch size: at most the smaller image side, rounded down to a multiple of 8 (cell 18).

    Difference from upstream: 1.16.2 and 1.15.3 computed ``(int(p / 8) - 1) * 8``, which drops 8 more pixels than
    needed (70 became 56, and 64 stayed 64 only because it was already a multiple).

    Raises
    ------
    ValueError
        If the images are smaller than the smallest usable patch (16 pixels).
    """
    notes: list[str] = []
    smallest = min(image_shape[-2:])
    if smallest < MIN_PATCH_SIZE:
        raise ValueError(f"the images are {smallest} pixels wide; patches need at least {MIN_PATCH_SIZE} pixels")
    patch = int(requested)
    if patch > smallest:
        patch = smallest
        notes.append(
            f"Your chosen patch_size is bigger than the xy dimension of your image; therefore the patch_size "
            f"chosen is now: {patch}"
        )
    if patch % PATCH_MULTIPLE:
        patch = max(MIN_PATCH_SIZE, patch // PATCH_MULTIPLE * PATCH_MULTIPLE)
        notes.append(f"patch_size not divisible by 8; therefore the patch_size chosen is now: {patch}")
    return PatchDecision(patch, tuple(notes))


def steps_per_epoch(n_patches: int, batch_size: int, requested: int) -> int:
    """Return the training steps per epoch: *requested*, or ``patches // batch_size + 1`` when it is 0 (cell 26)."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    return int(requested) if requested > 0 else n_patches // batch_size + 1


def validation_count(n_items: int, percentage_validation: float) -> int:
    """Return how many of *n_items* go to validation: ``int(n × percentage / 100)``, at least 1 (cell 26).

    Raises
    ------
    ValueError
        If the percentage is not between 1 and 50, or there are fewer than two items.
    """
    if not 1 <= percentage_validation <= 50:
        raise ValueError("percentage_validation must be between 1 and 50")
    if n_items < 2:
        raise ValueError("at least two patches are needed: one for training and one for validation")
    return min(n_items - 1, max(1, int(n_items * percentage_validation / 100)))
