"""Quality-control metrics of section 5.2 (cell 34 of both notebooks). Pure: no I/O.

Each image is first scaled to the ground truth so that their squared error is smallest (``norm_minmse``, adapted by
ZeroCostDL4Mic from Martin Weigert), then compared: SSIM map and mean (Gaussian weights, sigma 1.5), root squared error
map, NRMSE and PSNR.

Difference from upstream (owner decision, 2026-11-30): ZeroCostDL4Mic's "NRMSE" was ``sqrt(mean(|gt - x|))``, the
square root of the mean *absolute* error; this port computes the root mean squared error of the normalised images,
``sqrt(mean((gt - x)**2))``. The column keeps its name. :func:`upstream_nrmse` gives the old value for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-20


def percentile_normalised(image: np.ndarray, low: float = 3, high: float = 99.8) -> np.ndarray:
    """Return *image* scaled so its *low* and *high* percentiles become 0 and 1 (not clipped), as float32."""
    image = image.astype(np.float32, copy=False)
    lowest, highest = np.percentile(image, (low, high))
    return ((image - np.float32(lowest)) / (np.float32(highest) - np.float32(lowest) + np.float32(EPS))).astype(
        np.float32
    )


def norm_minmse(ground_truth: np.ndarray, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the ground truth (percentiles 0.1–99.9, centred) and *image* centred and scaled to it in least squares.

    Raises
    ------
    ValueError
        If the two images differ in shape, or *image* is constant (nothing to scale).
    """
    if ground_truth.shape != image.shape:
        raise ValueError(f"the images differ in shape: {ground_truth.shape} and {image.shape}")
    truth = percentile_normalised(ground_truth, 0.1, 99.9)
    x = image.astype(np.float32) - np.float32(np.mean(image))
    truth = truth - np.float32(np.mean(truth))
    variance = np.var(x.ravel())
    if variance == 0:
        raise ValueError("an image is constant: it cannot be compared with the ground truth")
    scale = np.cov(x.ravel(), truth.ravel())[0, 1] / variance
    return truth, (scale * x).astype(np.float32)


def ssim(ground_truth: np.ndarray, image: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the mean SSIM and the SSIM map of two normalised images (data range 1, Gaussian, sigma 1.5)."""
    from skimage.metrics import structural_similarity

    index, image_map = structural_similarity(
        ground_truth,
        image,
        data_range=1.0,
        full=True,
        gaussian_weights=True,
        use_sample_covariance=False,
        sigma=1.5,
    )
    return float(index), image_map.astype(np.float32)


def rse_map(ground_truth: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Return the root squared error map ``|gt - x|`` of two normalised images."""
    return np.sqrt(np.square(ground_truth - image)).astype(np.float32)


def nrmse(ground_truth: np.ndarray, image: np.ndarray) -> float:
    """Return the root mean squared error of two normalised images."""
    return float(np.sqrt(np.mean(np.square(ground_truth - image))))


def upstream_nrmse(ground_truth: np.ndarray, image: np.ndarray) -> float:
    """Return ZeroCostDL4Mic's "NRMSE", ``sqrt(mean(|gt - x|))`` (kept only to compare with old QC tables)."""
    return float(np.sqrt(np.mean(rse_map(ground_truth, image))))


def psnr(ground_truth: np.ndarray, image: np.ndarray) -> float:
    """Return the peak signal-to-noise ratio of two normalised images (data range 1)."""
    from skimage.metrics import peak_signal_noise_ratio

    return float(peak_signal_noise_ratio(ground_truth, image, data_range=1.0))


@dataclass(frozen=True)
class Comparison:
    """One image compared with its ground truth: the metrics and the two maps."""

    mssim: float
    nrmse: float
    psnr: float
    ssim_map: np.ndarray
    rse_map: np.ndarray


def compare(ground_truth: np.ndarray, image: np.ndarray) -> Comparison:
    """Return the section 5.2 comparison of *image* (a source or a prediction) with *ground_truth*."""
    truth, scaled = norm_minmse(ground_truth, image)
    index, ssim_image = ssim(truth, scaled)
    return Comparison(index, nrmse(truth, scaled), psnr(truth, scaled), ssim_image, rse_map(truth, scaled))


QC_COLUMNS = (
    "image #",
    "Prediction v. GT mSSIM",
    "Input v. GT mSSIM",
    "Prediction v. GT NRMSE",
    "Input v. GT NRMSE",
    "Prediction v. GT PSNR",
    "Input v. GT PSNR",
)
"""The columns of ``QC_metrics_<model>.csv``, exactly as upstream."""


def qc_row(name: str, prediction: Comparison, source: Comparison) -> dict[str, object]:
    """Return one row of the QC table."""
    values = (name, prediction.mssim, source.mssim, prediction.nrmse, source.nrmse, prediction.psnr, source.psnr)
    return dict(zip(QC_COLUMNS, values, strict=True))
