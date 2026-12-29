"""Classical object localization and segmentation operations."""

from .bounding_boxes import (
    BoundingBox,
    compute_box_statistics,
    draw_bounding_boxes,
    draw_rotated_boxes,
    extract_bounding_boxes,
    filter_bounding_boxes,
)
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
    "BoundingBox",
    "ContourDetectionConfig",
    "ContourStatistics",
    "MorphologyPipeline",
    "apply_morphology",
    "black_hat",
    "closing",
    "compute_box_statistics",
    "compute_contour_statistics",
    "detect_contours",
    "dilate",
    "draw_contour_labels",
    "draw_contours",
    "draw_bounding_boxes",
    "draw_rotated_boxes",
    "erode",
    "filter_contours",
    "filter_bounding_boxes",
    "extract_bounding_boxes",
    "gradient",
    "opening",
    "top_hat",
]
