"""Configurable morphology stage for binary masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.segmentation.morphology import apply_morphology

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class MorphologyConfig:
    """Enabled morphology operations and shared structuring-element settings."""

    opening: bool = True
    closing: bool = True
    erosion: bool = False
    dilation: bool = False
    kernel_shape: str = "Ellipse"
    kernel_size: int = 5
    iterations: int = 1


class MorphologicalProcessingStage:
    """Apply enabled operations in opening, closing, erosion, dilation order."""

    def process(self, image: Image, config: MorphologyConfig) -> Image:
        """Return a cleaned mask without mutating the input."""
        if image.ndim != 2:
            raise ValueError("morphology input must be a single-channel mask")
        output = image.copy()
        for enabled, operation in (
            (config.opening, "opening"),
            (config.closing, "closing"),
            (config.erosion, "erosion"),
            (config.dilation, "dilation"),
        ):
            if enabled:
                output = apply_morphology(
                    output,
                    operation,
                    kernel_shape=config.kernel_shape.lower(),
                    kernel_size=config.kernel_size,
                    iterations=config.iterations,
                )
        return output
