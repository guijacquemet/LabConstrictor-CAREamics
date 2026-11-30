import numpy as np
import pytest

from labconstrictor_careamics import metrics


def upstream_norm_minmse(gt, x):
    """ZeroCostDL4Mic's normalize + norm_minmse (cell 34), copied for comparison."""
    mi, ma = np.percentile(gt, 0.1), np.percentile(gt, 99.9)
    gt = ((gt.astype(np.float32) - mi) / (ma - mi + 1e-20)).astype(np.float32)
    x = x.astype(np.float32) - np.mean(x)
    gt = gt - np.mean(gt)
    scale = np.cov(x.flatten(), gt.flatten())[0, 1] / np.var(x.flatten())
    return gt, scale * x


def test_norm_minmse_matches_upstream():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 1000, (64, 64)).astype(np.float32)
    x = gt * 0.3 + rng.normal(0, 20, gt.shape).astype(np.float32)
    ours, reference = metrics.norm_minmse(gt, x), upstream_norm_minmse(gt, x)
    np.testing.assert_allclose(ours[0], reference[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ours[1], reference[1], rtol=1e-4, atol=1e-5)


def test_nrmse_is_now_a_root_mean_squared_error():
    gt = np.zeros((4, 4), np.float32)
    x = np.full((4, 4), 0.25, np.float32)
    assert metrics.nrmse(gt, x) == pytest.approx(0.25)
    # Upstream's value: sqrt(mean(|gt - x|)) = sqrt(0.25) = 0.5 (owner decision: fixed, CHANGELOG).
    assert metrics.upstream_nrmse(gt, x) == pytest.approx(0.5)


def test_compare_identical_images_is_perfect():
    gt = np.random.default_rng(1).uniform(0, 1, (64, 64)).astype(np.float32)
    comparison = metrics.compare(gt, gt * 3 + 5)
    assert comparison.mssim == pytest.approx(1.0, abs=1e-4)
    assert comparison.nrmse == pytest.approx(0.0, abs=1e-4)
    assert comparison.ssim_map.shape == gt.shape and comparison.ssim_map.dtype == np.float32


def test_qc_row_has_the_upstream_columns():
    gt = np.random.default_rng(2).uniform(0, 1, (32, 32)).astype(np.float32)
    comparison = metrics.compare(gt, gt + np.random.default_rng(3).normal(0, 0.1, gt.shape).astype(np.float32))
    row = metrics.qc_row("a.tif", comparison, comparison)
    assert tuple(row) == (
        "image #",
        "Prediction v. GT mSSIM",
        "Input v. GT mSSIM",
        "Prediction v. GT NRMSE",
        "Input v. GT NRMSE",
        "Prediction v. GT PSNR",
        "Input v. GT PSNR",
    )


def test_constant_images_are_refused():
    with pytest.raises(ValueError, match="constant"):
        metrics.norm_minmse(np.random.default_rng(0).uniform(size=(8, 8)), np.ones((8, 8)))
    with pytest.raises(ValueError, match="shape"):
        metrics.norm_minmse(np.ones((8, 8)), np.ones((8, 9)))
