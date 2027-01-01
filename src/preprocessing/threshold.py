"""Binary and adaptive segmentation threshold stage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class ThresholdConfig:
    """Threshold algorithm, polarity, and local-window controls."""

    method: str = "Otsu"
    value: int = 127
    block_size: int = 21
    constant_c: float = 4.0
    inverse: bool = False
    color_space: str = "RGB"


class ThresholdStage:
    """Convert grayscale or color input to a binary uint8 segmentation mask."""

    def process(self, image: Image, config: ThresholdConfig) -> Image:
        """Apply the configured threshold method."""
        if image.ndim == 2:
            gray = image
        elif config.color_space == "BGR":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif config.color_space in ("HSV", "LAB", "YCrCb"):
            inverse = {
                "HSV": cv2.COLOR_HSV2RGB,
                "LAB": cv2.COLOR_LAB2RGB,
                "YCrCb": cv2.COLOR_YCrCb2RGB,
            }[config.color_space]
            gray = cv2.cvtColor(cv2.cvtColor(image, inverse), cv2.COLOR_RGB2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        polarity = cv2.THRESH_BINARY_INV if config.inverse else cv2.THRESH_BINARY
        if config.method == "Manual Binary":
            _, result = cv2.threshold(gray, config.value, 255, polarity)
        elif config.method == "Otsu":
            _, result = cv2.threshold(gray, 0, 255, polarity | cv2.THRESH_OTSU)
        elif config.method in ("Adaptive Mean", "Adaptive Gaussian"):
            adaptive = (
                cv2.ADAPTIVE_THRESH_MEAN_C
                if config.method == "Adaptive Mean"
                else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            )
            result = cv2.adaptiveThreshold(
                gray, 255, adaptive, polarity, config.block_size, config.constant_c
            )
        else:
            raise ValueError(f"unsupported threshold method: {config.method}")
        return result
