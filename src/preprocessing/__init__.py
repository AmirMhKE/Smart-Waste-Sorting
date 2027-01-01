"""Composable image preprocessing operations for RGB and grayscale images."""

from .assessment import AdaptiveConfig, ImageAssessment, assess_image
from .adaptive_gaussian_threshold import AdaptiveGaussianThreshold, adaptive_gaussian_threshold
from .brightness import correct_brightness, exposure_stats
from .contrast import contrast_stats, enhance_contrast
from .noise import reduce_noise
from .pipeline import PreprocessingPipeline, PreprocessingStep
from .workbench import (
    ContourRejection,
    CropSizeFilteringStage,
    ObjectCrop,
    PreprocessingWorkbench,
    ProcessingStage,
    StageRecord,
    WorkbenchConfig,
    WorkbenchResult,
)

__all__ = [
    "AdaptiveConfig",
    "AdaptiveGaussianThreshold",
    "ImageAssessment",
    "PreprocessingPipeline",
    "PreprocessingStep",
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
