"""Low-contrast detection and color-safe contrast enhancement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .operations import Image, Mask, blend_roi, luminance, validate_image, validate_mask

ContrastMethod = Literal["clahe", "equalize", "gamma"]


@dataclass(frozen=True)
class ContrastConfig:
    """Contrast stage settings."""

    method: str = "CLAHE"
    clip_limit: float = 2.0
    tile_grid_size: int = 8


class ContrastEnhancementStage:
    """Enhance luminance while retaining the image's color information."""

    def process(self, image: NDArray[np.generic], config: ContrastConfig) -> Image:
        """Apply the selected enhancement, or return a copy when disabled."""
        source = validate_image(image)
        if config.method == "None":
            return source.copy()
        if config.method not in ("CLAHE", "Histogram Equalization"):
            raise ValueError(f"unsupported contrast method: {config.method}")
        method = "clahe" if config.method == "CLAHE" else "equalize"
        return enhance_contrast(
            source,
            method=method,
            clip_limit=config.clip_limit,
            tile_grid_size=(config.tile_grid_size, config.tile_grid_size),
            force=True,
        )


def contrast_stats(
    image: NDArray[np.generic], mask: Mask | None = None
) -> tuple[float, float, float]:
    """Return luminance standard deviation and 5th/95th percentile spread."""
    source = validate_image(image)
    selected = validate_mask(mask, source.shape[:2])
    values = luminance(source)
    if selected is not None:
        if not np.any(selected):
            raise ValueError("mask must select at least one pixel")
        values = values[selected]
    low, high = np.percentile(values, [5, 95])
    return float(np.std(values)), float(low), float(high)


def enhance_contrast(
    image: NDArray[np.generic],
    *,
    method: ContrastMethod = "clahe",
    mask: Mask | None = None,
    min_std: float = 32.0,
    min_percentile_range: float = 90.0,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    gamma: float = 0.85,
    force: bool = False,
) -> Image:
    """Enhance only low-contrast images/ROIs while retaining natural color.

    Contrast is measured on luminance. CLAHE is the default because it limits
    local amplification; ``equalize`` applies global histogram equalization,
    while ``gamma`` applies a simple luminance curve. An optional HxW mask
    restricts measurement and pixel replacement to that region.
    """
    source = validate_image(image)
    selected = validate_mask(mask, source.shape[:2])
    if clip_limit <= 0 or len(tile_grid_size) != 2 or min(tile_grid_size) < 1:
        raise ValueError("clip_limit and both tile dimensions must be positive")
    if not 0 < gamma <= 3:
        raise ValueError("gamma must be in the interval (0, 3]")
    std, low, high = contrast_stats(source, selected)
    if not force and std >= min_std and high - low >= min_percentile_range:
        return source.copy()

    if source.ndim == 2:
        gray = source
        if method == "clahe":
            processed = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(
                gray
            )
        elif method == "equalize":
            processed = cv2.equalizeHist(gray)
        elif method == "gamma":
            lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255, 0, 255).astype(
                np.uint8
            )
            processed = cv2.LUT(gray, lut)
        else:
            raise ValueError("method must be 'clahe', 'equalize', or 'gamma'")
        return blend_roi(source, processed, selected)

    ycc = cv2.cvtColor(source, cv2.COLOR_RGB2YCrCb)
    y = ycc[:, :, 0]
    if method == "clahe":
        enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size).apply(y)
    elif method == "equalize":
        enhanced = cv2.equalizeHist(y)
    elif method == "gamma":
        lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255, 0, 255).astype(
            np.uint8
        )
        enhanced = cv2.LUT(y, lut)
    else:
        raise ValueError("method must be 'clahe', 'equalize', or 'gamma'")
    ycc[:, :, 0] = enhanced
    processed = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return blend_roi(source, processed, selected)
