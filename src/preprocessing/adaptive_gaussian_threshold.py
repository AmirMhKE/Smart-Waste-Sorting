"""Adaptive Gaussian thresholding for classical waste object localization.

The returned image is intended for morphology and object localization only.
Keep the original RGB image separately for extracting classifier crops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .operations import Image, luminance, validate_image

ThresholdType = Literal[cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV]
ROI = tuple[int, int, int, int]


@dataclass(frozen=True)
class AdaptiveGaussianThreshold:
    """Configurable adaptive Gaussian threshold operation.

    Args:
        block_size: Odd neighborhood width/height, at least 3.
        c: Value subtracted from the local weighted mean.
        max_value: Binary foreground value in the range 1 through 255.
        threshold_type: OpenCV binary polarity (binary or inverse binary).

    ``roi`` uses the ``(x, y, width, height)`` convention. Outside the ROI,
    output pixels retain their grayscale input values; inside, they are binary.
    """

    block_size: int = 11
    c: float = 2.0
    max_value: int = 255
    threshold_type: ThresholdType = cv2.THRESH_BINARY

    def __post_init__(self) -> None:
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
            raise TypeError("block_size must be an integer")
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer greater than or equal to 3")
        if isinstance(self.c, bool) or not isinstance(self.c, (int, float)):
            raise TypeError("c must be a finite number")
        if not np.isfinite(self.c):
            raise ValueError("c must be finite")
        if isinstance(self.max_value, bool) or not isinstance(self.max_value, int):
            raise TypeError("max_value must be an integer")
        if not 1 <= self.max_value <= 255:
            raise ValueError("max_value must be between 1 and 255")
        if (
            isinstance(self.threshold_type, bool)
            or not isinstance(self.threshold_type, int)
            or self.threshold_type not in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV)
        ):
            raise ValueError("threshold_type must be cv2.THRESH_BINARY or cv2.THRESH_BINARY_INV")

    def apply(self, image: NDArray[np.generic], roi: ROI | None = None) -> Image:
        """Convert input to grayscale and apply adaptive Gaussian thresholding.

        Args:
            image: Non-empty uint8 grayscale or RGB image.
            roi: Optional ``(x, y, width, height)`` rectangle to threshold.

        Returns:
            A uint8 grayscale/binary image with the same height and width.

        Raises:
            TypeError: If image or ROI components have unsupported types.
            ValueError: If the image or ROI dimensions are invalid.
        """
        source = validate_image(image)
        gray = luminance(source)
        if roi is None:
            return self._threshold(gray)

        x, y, width, height = self._validate_roi(roi, gray.shape)
        if width < self.block_size or height < self.block_size:
            raise ValueError("ROI width and height must each be at least block_size")
        result = gray.copy()
        region = gray[y : y + height, x : x + width]
        result[y : y + height, x : x + width] = self._threshold(region)
        return result

    def _threshold(self, gray: Image) -> Image:
        return cv2.adaptiveThreshold(
            gray,
            self.max_value,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            self.threshold_type,
            self.block_size,
            float(self.c),
        )

    @staticmethod
    def _validate_roi(roi: ROI, shape: tuple[int, int]) -> ROI:
        if not isinstance(roi, tuple) or len(roi) != 4:
            raise TypeError("roi must be a tuple of (x, y, width, height)")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in roi):
            raise TypeError("ROI coordinates and dimensions must be integers")
        x, y, width, height = roi
        image_height, image_width = shape
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("ROI coordinates must be non-negative and dimensions positive")
        if x + width > image_width or y + height > image_height:
            raise ValueError("ROI must fit within the image bounds")
        return roi


def adaptive_gaussian_threshold(
    image: NDArray[np.generic],
    *,
    block_size: int = 11,
    c: float = 2.0,
    max_value: int = 255,
    threshold_type: ThresholdType = cv2.THRESH_BINARY,
    roi: ROI | None = None,
) -> Image:
    """Convenience function for a single adaptive Gaussian threshold call.

    For repeated processing, instantiate :class:`AdaptiveGaussianThreshold`
    once and call :meth:`AdaptiveGaussianThreshold.apply` for each image.
    """
    operation = AdaptiveGaussianThreshold(block_size, c, max_value, threshold_type)
    return operation.apply(image, roi=roi)
