"""Composable manual and adaptive image preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .assessment import AdaptiveConfig, ImageAssessment, assess_image
from .brightness import correct_brightness
from .contrast import enhance_contrast
from .noise import reduce_noise
from .operations import Image, validate_image, validate_mask

OperationName = Literal["noise", "brightness", "contrast"]
PipelineMode = Literal["manual", "adaptive"]
_OPERATIONS = {
    "noise": reduce_noise,
    "brightness": correct_brightness,
    "contrast": enhance_contrast,
}


@dataclass
class PreprocessingStep:
    """One named operation in a pipeline.

    ``params`` are passed as keyword arguments to the operation. Set
    ``enabled=False`` to skip the step while retaining its position.
    """

    operation: OperationName
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.operation not in _OPERATIONS:
            raise ValueError(f"unknown operation: {self.operation}")


class PreprocessingPipeline:
    """Apply ordered steps manually or select them from per-image assessment.

    Args:
        steps: Ordered sequence of ``PreprocessingStep`` objects. The list can
            be edited to reorder, enable, or disable operations at runtime. In
            adaptive mode, omitted steps enable noise, brightness, and contrast
            in that order; explicitly passing an empty list disables all steps.
        mode: ``manual`` always runs enabled steps. ``adaptive`` analyzes each
            current image before each enabled step and skips operations whose
            quality assessment does not identify a region to improve.
        adaptive_config: Thresholds and tile layout for adaptive assessment.

    Example:
        >>> pipeline = PreprocessingPipeline(mode="adaptive")
        >>> result = pipeline.process(rgb_image)
    """

    def __init__(
        self,
        steps: list[PreprocessingStep] | None = None,
        *,
        mode: PipelineMode = "manual",
        adaptive_config: AdaptiveConfig | None = None,
    ) -> None:
        if mode not in ("manual", "adaptive"):
            raise ValueError("mode must be 'manual' or 'adaptive'")
        if steps is None and mode == "adaptive":
            steps = [PreprocessingStep("noise"), PreprocessingStep("brightness"), PreprocessingStep("contrast")]
        self.steps = list(steps or [])
        self.mode = mode
        self.adaptive_config = adaptive_config or AdaptiveConfig()
        self.last_assessment: ImageAssessment | None = None

    def analyze(self, image: NDArray[Any]) -> ImageAssessment:
        """Analyze an image without modifying it and return quality/ROI metrics."""
        assessment = assess_image(image, self.adaptive_config)
        self.last_assessment = assessment
        return assessment

    @staticmethod
    def _feather_mask(
        mask: NDArray[np.bool_], config: AdaptiveConfig
    ) -> NDArray[np.float32]:
        """Create a soft ROI alpha mask to reduce visible tile boundaries."""
        alpha = mask.astype(np.float32)
        if not np.any(mask) or config.feather_fraction == 0:
            return alpha
        tile_scale = min(
            mask.shape[0] / config.tile_rows,
            mask.shape[1] / config.tile_cols,
        )
        sigma = max(0.5, tile_scale * config.feather_fraction)
        softened = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # Keep fully selected interiors strong while softly reducing the edge.
        return np.maximum(alpha * 0.75, softened)

    @staticmethod
    def _blend_alpha(original: Image, processed: Image, alpha: NDArray[np.float32]) -> Image:
        """Blend a local operation with its input using a per-pixel alpha map."""
        if original.ndim == 3:
            alpha = alpha[:, :, None]
        values = original.astype(np.float32) * (1.0 - alpha) + processed.astype(np.float32) * alpha
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)

    def _process_adaptive(self, result: Image) -> Image:
        for step in self.steps:
            if not step.enabled:
                continue
            assessment = self.analyze(result)
            auto_mask = getattr(assessment, f"{step.operation}_mask")
            if not np.any(auto_mask):
                continue

            alpha = self._feather_mask(auto_mask, self.adaptive_config)
            params = dict(step.params)
            explicit_mask = params.pop("mask", None)
            if explicit_mask is not None:
                requested = validate_mask(explicit_mask, result.shape[:2])
                assert requested is not None
                alpha *= requested
            active = alpha > 0.01
            if not np.any(active):
                continue
            processed = _OPERATIONS[step.operation](result, mask=active, **params)
            result = self._blend_alpha(result, processed, alpha)
        return result

    def process(self, image: NDArray[Any]) -> Image:
        """Run configured steps and return an optimized uint8 image.

        Manual mode always runs enabled steps. Adaptive mode assesses exposure,
        contrast, and noise and applies each enabled operation only where its
        configured thresholds indicate likely degradation.
        """
        result = validate_image(image).copy()
        if self.mode == "adaptive":
            self.analyze(result)
            return self._process_adaptive(result)
        for step in self.steps:
            if step.enabled:
                result = _OPERATIONS[step.operation](result, **step.params)
        return result

    def add(self, operation: OperationName, **params: Any) -> PreprocessingStep:
        """Append an enabled step and return it for later configuration."""
        step = PreprocessingStep(operation=operation, params=params)
        self.steps.append(step)
        return step

    def enable(self, operation: OperationName, enabled: bool = True) -> None:
        """Set all steps with the given operation name to enabled/disabled."""
        for step in self.steps:
            if step.operation == operation:
                step.enabled = enabled
