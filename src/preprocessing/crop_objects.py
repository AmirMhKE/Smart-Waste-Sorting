"""Original RGB object cropping with masks and contour metadata."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from src.segmentation.bounding_boxes import compute_box_statistics
from src.segmentation.crop_objects import CropMetadata, crop_single_object

from .contour_filter import FilteredContour

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class ObjectCrop:
    """Original RGB crop and binary mask paired with geometry statistics."""

    image: Image
    mask: Image
    metadata: CropMetadata
    area: float
    aspect_ratio: float
    solidity: float
    circularity: float


@dataclass(frozen=True)
class ObjectCroppingConfig:
    """Padding applied to each accepted bounding rectangle."""

    padding: int = 0


class ObjectCroppingStage:
    """Extract each accepted object from the preserved source RGB image."""

    def process(
        self, rgb: Image, contours: list[FilteredContour], config: ObjectCroppingConfig
    ) -> list[ObjectCrop]:
        """Create independent RGB and binary mask crops for accepted contours."""
        if config.padding < 0:
            raise ValueError("crop padding must be non-negative")
        image_height, image_width = rgb.shape[:2]
        crops: list[ObjectCrop] = []
        for object_id, item in enumerate(contours):
            box = compute_box_statistics(item.contour, box_id=object_id)
            cropped = crop_single_object(
                rgb, box, padding_enabled=config.padding > 0, padding_size=config.padding
            )
            x, y, width, height = box.rect
            mask = np.zeros((image_height, image_width), dtype=np.uint8)
            cv2.drawContours(mask, [item.contour], -1, 255, -1)
            x0, y0 = cropped.metadata.crop_x, cropped.metadata.crop_y
            x1, y1 = x0 + cropped.metadata.crop_width, y0 + cropped.metadata.crop_height
            crops.append(
                ObjectCrop(
                    cropped.image,
                    mask[y0:y1, x0:x1].copy(),
                    cropped.metadata,
                    item.area,
                    item.aspect_ratio,
                    item.solidity,
                    item.circularity,
                )
            )
        return crops
