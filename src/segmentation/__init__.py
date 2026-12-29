"""Classical object localization and segmentation operations."""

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
    "MorphologyPipeline",
    "apply_morphology",
    "black_hat",
    "closing",
    "dilate",
    "erode",
    "gradient",
    "opening",
    "top_hat",
]
