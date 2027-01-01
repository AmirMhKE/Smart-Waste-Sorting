"""Color-space conversion stage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class ColorSpaceConfig:
    """Destination color space and optional zero-based channel selection."""

    color_space: str = "Grayscale"
    channel: str = "All"


class ColorSpaceConversionStage:
    """Convert an RGB image to RGB, BGR, gray, HSV, LAB, or YCrCb."""

    _CODES = {
        "BGR": cv2.COLOR_RGB2BGR,
        "Grayscale": cv2.COLOR_RGB2GRAY,
        "HSV": cv2.COLOR_RGB2HSV,
        "LAB": cv2.COLOR_RGB2LAB,
        "YCrCb": cv2.COLOR_RGB2YCrCb,
    }

    def process(self, image: Image, config: ColorSpaceConfig) -> Image:
        """Convert the image and optionally extract one color channel."""
        if config.color_space == "RGB":
            output = image.copy()
        elif config.color_space in self._CODES:
            output = cv2.cvtColor(image, self._CODES[config.color_space])
        else:
            raise ValueError(f"unsupported color space: {config.color_space}")
        if config.channel != "All":
            if output.ndim != 3 or config.channel not in ("0", "1", "2"):
                raise ValueError("channel selection requires a three-channel color space")
            output = output[:, :, int(config.channel)].copy()
        return output
