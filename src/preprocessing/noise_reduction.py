"""Configurable noise reduction stage for RGB and grayscale images."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .noise import reduce_noise

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class NoiseReductionConfig:
    """Noise filter and OpenCV parameters."""

    method: str = "Bilateral Filter"
    kernel_size: int = 5
    gaussian_sigma: float = 1.0
    bilateral_color_sigma: float = 50.0
    bilateral_space_sigma: float = 50.0
    border_type: str = "reflect101"


class NoiseReductionStage:
    """Apply one configurable denoising filter."""

    _BORDERS = {
        "constant": cv2.BORDER_CONSTANT,
        "replicate": cv2.BORDER_REPLICATE,
        "reflect": cv2.BORDER_REFLECT,
        "reflect101": cv2.BORDER_REFLECT_101,
    }

    def process(self, image: Image, config: NoiseReductionConfig) -> Image:
        """Return a denoised copy; filtering never mutates its input."""
        border = self._BORDERS[config.border_type.lower()]
        methods = {
            "None": "none",
            "Gaussian Blur": "gaussian",
            "Median Blur": "median",
            "Bilateral Filter": "bilateral",
        }
        try:
            method = methods[config.method]
        except KeyError as exc:
            raise ValueError(f"unsupported noise reduction method: {config.method}") from exc
        return reduce_noise(
            image,
            method=method,
            kernel_size=config.kernel_size,
            sigma=config.gaussian_sigma,
            color_sigma=config.bilateral_color_sigma,
            space_sigma=config.bilateral_space_sigma,
            border_type=border,
        )
