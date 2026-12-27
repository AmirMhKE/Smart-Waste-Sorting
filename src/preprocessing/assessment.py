"""Image quality assessment and adaptive ROI selection for preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .brightness import exposure_stats
from .contrast import contrast_stats
from .operations import Image, validate_image


@dataclass(frozen=True)
class AdaptiveConfig:
    """Thresholds and spatial scale for adaptive preprocessing.

    ``tile_rows`` and ``tile_cols`` define the grid used to find localized
    degradation. Selected tiles are joined and softly feathered at their edges.
    Noise is estimated from robust Laplacian statistics in low-gradient pixels.
    All thresholds are configurable for the camera and dataset in use.
    """

    tile_rows: int = 4
    tile_cols: int = 4
    underexposed_mean: float = 75.0
    overexposed_mean: float = 185.0
    extreme_fraction: float = 0.35
    contrast_min_std: float = 32.0
    contrast_min_range: float = 90.0
    noise_sigma_threshold: float = 7.0
    flat_gradient_threshold: float = 10.0
    minimum_flat_fraction: float = 0.1
    feather_fraction: float = 0.12

    def __post_init__(self) -> None:
        if self.tile_rows < 1 or self.tile_cols < 1:
            raise ValueError("tile_rows and tile_cols must be positive")
        if not 0 <= self.underexposed_mean < self.overexposed_mean <= 255:
            raise ValueError("exposure means must satisfy 0 <= underexposed < overexposed <= 255")
        if not 0 <= self.extreme_fraction <= 1:
            raise ValueError("extreme_fraction must be between 0 and 1")
        if self.contrast_min_std < 0 or self.contrast_min_range < 0:
            raise ValueError("contrast thresholds must be nonnegative")
        if self.noise_sigma_threshold < 0 or self.flat_gradient_threshold < 0:
            raise ValueError("noise thresholds must be nonnegative")
        if not 0 <= self.minimum_flat_fraction <= 1 or not 0 <= self.feather_fraction <= 0.5:
            raise ValueError("flat fraction must be in [0, 1] and feather fraction in [0, 0.5]")


@dataclass(frozen=True)
class ImageAssessment:
    """Measured image condition and recommended preprocessing regions."""

    mean_luminance: float
    dark_fraction: float
    bright_fraction: float
    luminance_std: float
    contrast_range: float
    noise_sigma: float
    exposure_mask: NDArray[np.bool_]
    contrast_mask: NDArray[np.bool_]
    noise_mask: NDArray[np.bool_]

    @property
    def recommended_operations(self) -> tuple[str, ...]:
        """Names of operations whose assessment masks contain selected pixels."""
        return tuple(
            name
            for name, mask in (
                ("noise", self.noise_mask),
                ("brightness", self.exposure_mask),
                ("contrast", self.contrast_mask),
            )
            if bool(np.any(mask))
        )


def _tile_bounds(length: int, count: int) -> list[tuple[int, int]]:
    """Split an axis into nonempty intervals that cover every pixel."""
    count = min(count, length)
    return [(i * length // count, (i + 1) * length // count) for i in range(count)]


def _estimate_noise(gray: NDArray[np.uint8], config: AdaptiveConfig) -> float:
    """Estimate sensor-like noise from Laplacian MAD in smooth image areas."""
    if min(gray.shape) < 3:
        return 0.0
    gray_float = gray.astype(np.float32)
    laplacian = cv2.Laplacian(gray_float, cv2.CV_32F, ksize=1)
    gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    flat = cv2.magnitude(gx, gy) <= config.flat_gradient_threshold
    if float(np.mean(flat)) < config.minimum_flat_fraction:
        return 0.0
    samples = laplacian[flat]
    if samples.size < 16:
        return 0.0
    centered = samples - np.median(samples)
    mad = float(np.median(np.abs(centered)))
    # For the 4-neighbor Laplacian, white-noise response std is sqrt(20)*sigma.
    return mad * 1.4826 / np.sqrt(20.0)


def assess_image(
    image: NDArray[np.generic], config: AdaptiveConfig | None = None
) -> ImageAssessment:
    """Measure exposure, contrast, and noise globally and on image tiles.

    Returned masks identify tiles where the corresponding operation is likely
    useful. The pipeline can use these masks to preserve unaffected regions.
    """
    source = validate_image(image)
    settings = config or AdaptiveConfig()
    height, width = source.shape[:2]
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY) if source.ndim == 3 else source
    global_mean, global_dark, global_bright = exposure_stats(source)
    global_std, global_low, global_high = contrast_stats(source)
    global_noise = _estimate_noise(gray, settings)

    exposure_mask = np.zeros((height, width), dtype=bool)
    contrast_mask = np.zeros((height, width), dtype=bool)
    noise_mask = np.zeros((height, width), dtype=bool)
    row_ranges = _tile_bounds(height, settings.tile_rows)
    col_ranges = _tile_bounds(width, settings.tile_cols)
    noise_values: list[float] = []

    for y0, y1 in row_ranges:
        for x0, x1 in col_ranges:
            tile = source[y0:y1, x0:x1]
            mean, dark, bright = exposure_stats(tile)
            std, low, high = contrast_stats(tile)
            tile_gray = gray[y0:y1, x0:x1]
            noise = _estimate_noise(tile_gray, settings)
            noise_values.append(noise)

            if (
                mean < settings.underexposed_mean
                or mean > settings.overexposed_mean
                or max(dark, bright) >= settings.extreme_fraction
            ):
                exposure_mask[y0:y1, x0:x1] = True
            if std < settings.contrast_min_std or high - low < settings.contrast_min_range:
                contrast_mask[y0:y1, x0:x1] = True
            if noise > settings.noise_sigma_threshold:
                noise_mask[y0:y1, x0:x1] = True

    # Whole-image measurements can catch gradual degradation that falls just
    # across tile boundaries or is too subtle to trip an individual tile.
    if (
        global_mean < settings.underexposed_mean
        or global_mean > settings.overexposed_mean
        or max(global_dark, global_bright) >= settings.extreme_fraction
    ):
        exposure_mask[:, :] = True
    if global_std < settings.contrast_min_std or global_high - global_low < settings.contrast_min_range:
        contrast_mask[:, :] = True
    if global_noise > settings.noise_sigma_threshold and not np.any(noise_mask):
        noise_mask[:, :] = True

    return ImageAssessment(
        mean_luminance=global_mean,
        dark_fraction=global_dark,
        bright_fraction=global_bright,
        luminance_std=global_std,
        contrast_range=global_high - global_low,
        noise_sigma=max([global_noise, *noise_values], default=0.0),
        exposure_mask=exposure_mask,
        contrast_mask=contrast_mask,
        noise_mask=noise_mask,
    )
