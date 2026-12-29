"""Classical object localization and segmentation operations."""

from .contour_detection import (
    ContourDetectionConfig,
    ContourStatistics,
    compute_contour_statistics,
    detect_contours,
    draw_contour_labels,
    draw_contours,
    filter_contours,
)
from .morphology import (
    MorphologyPipeline,
    apply_morphology,
    black_hat,
    closing,
    dilate,
    erode,
    gradient,
    opening,
    top_hat,
)

__all__ = [
    "ContourDetectionConfig",
    "ContourStatistics",
    "MorphologyPipeline",
    "apply_morphology",
    "black_hat",
    "closing",
    "compute_contour_statistics",
    "detect_contours",
    "dilate",
    "draw_contour_labels",
    "draw_contours",
    "erode",
    "filter_contours",
    "gradient",
    "opening",
    "top_hat",
]
