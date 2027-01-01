"""Independent Canny, Sobel, and Scharr edge detection stage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class EdgeDetectionConfig:
    """Edge detector and its algorithm-specific parameters."""

    method: str = "None"
    canny_low: int = 60
    canny_high: int = 150
    sobel_kernel: int = 3


class EdgeDetectionStage:
    """Compute an edge map from a grayscale signal or segmentation mask."""

    def process(self, image: Image, config: EdgeDetectionConfig) -> Image:
        """Apply the selected operator, returning uint8 output."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if config.method == "None":
            return image.copy()
        if config.method == "Canny":
            return cv2.Canny(gray, config.canny_low, config.canny_high)
        if config.method == "Sobel":
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=config.sobel_kernel)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=config.sobel_kernel)
            return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
        if config.method == "Scharr":
            gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
            return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
        raise ValueError(f"unsupported edge detector: {config.method}")
