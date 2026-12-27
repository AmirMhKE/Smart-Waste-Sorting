"""Exposure analysis and restrained brightness correction."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from .operations import Image, Mask, blend_roi, luminance, validate_image, validate_mask


def exposure_stats(
    image: NDArray[np.generic], mask: Mask | None = None
) -> tuple[float, float, float]:
    """Return mean, dark-pixel fraction, and bright-pixel fraction for an area.

    Dark pixels have luminance below 45; bright pixels are above 210. An
    optional mask selects the region to measure. Fractions are in [0, 1].
    """
    source = validate_image(image)
    selected = validate_mask(mask, source.shape[:2])
    values = luminance(source)
    if selected is not None:
        if not np.any(selected):
            raise ValueError("mask must select at least one pixel")
        values = values[selected]
    return (
        float(np.mean(values)),
        float(np.mean(values < 45)),
        float(np.mean(values > 210)),
    )


def correct_brightness(
    image: NDArray[np.generic],
    *,
    mask: Mask | None = None,
    low_mean: float = 75.0,
    high_mean: float = 185.0,
    target_mean: float = 128.0,
    max_gamma: float = 1.8,
    min_gamma: float = 0.6,
    clip_limit: float = 1.5,
) -> Image:
    """Automatically correct substantially under/overexposed image regions.

    A region is corrected when its mean luminance falls outside ``low_mean``
    and ``high_mean``, or when at least 35% of its pixels are near black/white.
    Gamma is estimated from mean luminance and bounded to avoid harsh shifts.
    A mild luminance CLAHE pass restores local detail after the gamma mapping.
    Only masked pixels are replaced when ``mask`` is supplied.
    """
    source = validate_image(image)
    selected = validate_mask(mask, source.shape[:2])
    if not (0 <= low_mean < target_mean < high_mean <= 255):
        raise ValueError("expected 0 <= low_mean < target_mean < high_mean <= 255")
    if not (0 < min_gamma <= 1 <= max_gamma) or clip_limit <= 0:
        raise ValueError("gamma bounds must bracket 1 and clip_limit must be positive")
    mean, dark_fraction, bright_fraction = exposure_stats(source, selected)
    if low_mean <= mean <= high_mean and dark_fraction < 0.35 and bright_fraction < 0.35:
        return source.copy()

    safe_mean = max(mean, 1.0)
    gamma = float(np.clip(np.log(target_mean / 255.0) / np.log(safe_mean / 255.0), min_gamma, max_gamma))
    lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
    if source.ndim == 2:
        processed = cv2.LUT(source, lut)
    else:
        ycc = cv2.cvtColor(source, cv2.COLOR_RGB2YCrCb)
        ycc[:, :, 0] = cv2.LUT(ycc[:, :, 0], lut)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        ycc[:, :, 0] = clahe.apply(ycc[:, :, 0])
        processed = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return blend_roi(source, processed, selected)
