"""Independent inclusive bounding-box size filtering stage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

from .contour_filter import ContourRejection, FilteredContour


@dataclass(frozen=True)
class CropSizeConfig:
    """Minimum and maximum crop box dimensions in pixels."""

    min_crop_width: int = 1
    min_crop_height: int = 1
    max_crop_width: int = 4096
    max_crop_height: int = 4096


@dataclass
class CropSizeFilterResult:
    """Contours accepted by crop size plus detailed size rejections."""

    accepted: list[FilteredContour]
    rejected: list[ContourRejection]
    rejected_by_min_width: int
    rejected_by_min_height: int
    rejected_by_max_width: int
    rejected_by_max_height: int


class CropSizeFilteringStage:
    """Reject geometrically valid contours whose crop dimensions are out of range."""

    def process(
        self, contours: list[FilteredContour], config: CropSizeConfig
    ) -> CropSizeFilterResult:
        """Apply all four inclusive width and height limits."""
        limits = (
            config.min_crop_width,
            config.min_crop_height,
            config.max_crop_width,
            config.max_crop_height,
        )
        if any(
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 for limit in limits
        ):
            raise ValueError("crop size limits must be positive integers")
        if (
            config.min_crop_width > config.max_crop_width
            or config.min_crop_height > config.max_crop_height
        ):
            raise ValueError("minimum crop dimensions cannot exceed maximum dimensions")
        accepted: list[FilteredContour] = []
        rejected: list[ContourRejection] = []
        counters = [0, 0, 0, 0]
        for index, item in enumerate(contours):
            x, y, width, height = cv2.boundingRect(item.contour)
            reasons: list[str] = []
            checks = (
                (width < config.min_crop_width, "Width below minimum threshold", 0),
                (height < config.min_crop_height, "Height below minimum threshold", 1),
                (width > config.max_crop_width, "Width above maximum threshold", 2),
                (height > config.max_crop_height, "Height above maximum threshold", 3),
            )
            for failed, reason, counter_index in checks:
                if failed:
                    reasons.append(reason)
                    counters[counter_index] += 1
            if reasons:
                rejected.append(ContourRejection(index, (x, y, width, height), tuple(reasons)))
            else:
                accepted.append(item)
        return CropSizeFilterResult(accepted, rejected, *counters)
