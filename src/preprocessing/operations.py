"""Shared validation and blending helpers for image preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Mask = NDArray[np.generic]


def validate_image(image: NDArray[np.generic]) -> Image:
    """Validate an RGB or grayscale image and return its uint8 representation.

    Preprocessing functions expect an ``H x W x 3`` RGB array or an ``H x W``
    grayscale array. Values must be uint8 so OpenCV's color and histogram
    operations have predictable ranges. The input is not modified.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("image must have shape (height, width) or (height, width, 3)")
    if image.size == 0:
        raise ValueError("image cannot be empty")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    return image


def validate_mask(mask: Mask | None, shape: tuple[int, int]) -> NDArray[np.bool_] | None:
    """Normalize an optional 2-D ROI mask; nonzero pixels are selected."""
    if mask is None:
        return None
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.shape != shape:
        raise ValueError("mask must be a 2-D NumPy array matching the image height and width")
    return mask.astype(bool, copy=False)


def blend_roi(original: Image, processed: Image, mask: Mask | None) -> Image:
    """Return processed pixels inside ``mask`` and original pixels outside it."""
    if mask is None:
        return processed
    selected = validate_mask(mask, original.shape[:2])
    assert selected is not None
    result = original.copy()
    result[selected] = processed[selected]
    return result


def luminance(image: Image) -> NDArray[np.uint8]:
    """Return perceptual luminance for an RGB or grayscale image."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
