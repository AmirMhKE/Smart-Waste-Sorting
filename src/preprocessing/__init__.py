"""Composable image preprocessing operations for RGB and grayscale images."""

from .adaptive_gaussian_threshold import AdaptiveGaussianThreshold, adaptive_gaussian_threshold
from .assessment import AdaptiveConfig, ImageAssessment, assess_image
from .brightness import correct_brightness, exposure_stats
from .contour_filter import ContourRejection
from .contrast import contrast_stats, enhance_contrast
from .crop_filter import CropSizeFilteringStage
from .crop_objects import ObjectCrop
from .noise import reduce_noise
from .pipeline import (
    PreprocessingConfig,
    PreprocessingPipeline,
    PreprocessingResult,
    ProcessingStage,
    StageRecord,
)
from .workbench import PreprocessingWorkbench, WorkbenchConfig, WorkbenchResult

__all__ = [
    "AdaptiveConfig",
    "AdaptiveGaussianThreshold",
    "ImageAssessment",
    "PreprocessingPipeline",
    "PreprocessingConfig",
    "PreprocessingResult",
    "PreprocessingWorkbench",
    "CropSizeFilteringStage",
    "ContourRejection",
    "ProcessingStage",
    "StageRecord",
    "WorkbenchConfig",
    "WorkbenchResult",
    "ObjectCrop",
    "assess_image",
    "adaptive_gaussian_threshold",
    "contrast_stats",
    "correct_brightness",
    "enhance_contrast",
    "exposure_stats",
    "reduce_noise",
]
