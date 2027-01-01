"""Geometric contour filtering with per-contour rejection reasons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.segmentation.contour_detection import compute_contour_statistics

Contour = NDArray[np.int32]


@dataclass(frozen=True)
class ContourFilterConfig:
    """Inclusive geometric criteria used to accept object contours."""

    min_area: float = 100.0
    max_area: float = 0.0
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float = 100.0
    min_solidity: float = 0.0
    min_circularity: float = 0.0


@dataclass(frozen=True)
class ContourRejection:
    """Rejected contour index, bounding rectangle, and all rejection reasons."""

    contour_index: int
    bbox: tuple[int, int, int, int]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FilteredContour:
    """Accepted contour plus statistics used by downstream crop stages."""

    contour: Contour
    area: float
    aspect_ratio: float
    solidity: float
    circularity: float
    bbox: tuple[int, int, int, int]
    source_index: int


@dataclass
class ContourFilterResult:
    """Accepted contours and explainable geometric rejections."""

    accepted: list[FilteredContour]
    rejected: list[ContourRejection]


class ContourFilteringStage:
    """Filter contours by area, aspect ratio, solidity, and circularity."""

    def process(self, contours: list[Contour], config: ContourFilterConfig) -> ContourFilterResult:
        """Evaluate all criteria and retain rejection reasons per contour."""
        accepted: list[FilteredContour] = []
        rejected: list[ContourRejection] = []
        for index, contour in enumerate(contours):
            stats = compute_contour_statistics(contour)
            circularity = 4 * np.pi * stats.area / stats.perimeter**2 if stats.perimeter else 0.0
            reasons: list[str] = []
            if stats.area < config.min_area:
                reasons.append("Area below minimum")
            if config.max_area > 0 and stats.area > config.max_area:
                reasons.append("Area above maximum")
            if not config.min_aspect_ratio <= stats.aspect_ratio <= config.max_aspect_ratio:
                reasons.append("Aspect ratio outside range")
            if stats.solidity < config.min_solidity:
                reasons.append("Solidity below minimum")
            if circularity < config.min_circularity:
                reasons.append("Circularity below minimum")
            if reasons:
                rejected.append(
                    ContourRejection(
                        index, stats.bounding_rect, ("Failed contour filtering", *reasons)
                    )
                )
            else:
                accepted.append(
                    FilteredContour(
                        contour,
                        stats.area,
                        stats.aspect_ratio,
                        stats.solidity,
                        float(circularity),
                        stats.bounding_rect,
                        index,
                    )
                )
        return ContourFilterResult(accepted, rejected)
