"""Configurable noise reduction filters with optional ROI processing."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .operations import Image, Mask, blend_roi, validate_image, validate_mask

NoiseMethod = Literal["gaussian", "median", "bilateral", "none"]


def reduce_noise(
    image: NDArray[np.generic],
    *,
    method: NoiseMethod = "bilateral",
    mask: Mask | None = None,
    kernel_size: int = 5,
    sigma: float = 1.0,
    color_sigma: float = 50.0,
    space_sigma: float = 50.0,
    border_type: int = cv2.BORDER_REFLECT_101,
) -> Image:
    """Denoise an RGB or grayscale image, optionally only within an ROI.

    Args:
        image: uint8 RGB (not BGR) or grayscale image.
        method: ``gaussian``, ``median``, or edge-preserving ``bilateral``.
        mask: Optional HxW boolean/nonzero mask. Pixels outside it are unchanged.
        kernel_size: Positive odd filter width. Median and bilateral filters need
            at least 3; Gaussian also accepts 1 (no-op).
        sigma: Gaussian standard deviation in pixels.
        color_sigma: Bilateral color distance sigma.
        space_sigma: Bilateral spatial distance sigma.

    Returns:
        A new uint8 image with the same shape as ``image``.
    """
    source = validate_image(image)
    validate_mask(mask, source.shape[:2])
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if method in ("median", "bilateral") and kernel_size < 3:
        raise ValueError(f"{method} filtering requires kernel_size >= 3")
    if sigma < 0 or color_sigma <= 0 or space_sigma <= 0:
        raise ValueError("sigma must be nonnegative and bilateral sigmas must be positive")

    if method == "none":
        return source.copy()
    if method == "gaussian":
        processed = cv2.GaussianBlur(
            source, (kernel_size, kernel_size), sigma, borderType=border_type
        )
    elif method == "median":
        processed = cv2.medianBlur(source, kernel_size)
    elif method == "bilateral":
        processed = cv2.bilateralFilter(
            source, kernel_size, color_sigma, space_sigma, borderType=border_type
        )
    else:
        raise ValueError("method must be 'none', 'gaussian', 'median', or 'bilateral'")
    return blend_roi(source, processed, mask)
