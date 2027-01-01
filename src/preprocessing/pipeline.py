"""Canonical configurable preprocessing and object-localization pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from .color_space import ColorSpaceConfig, ColorSpaceConversionStage
from .contour_filter import (
    ContourFilterConfig,
    ContourFilteringStage,
    ContourRejection,
    FilteredContour,
)
from .contours import ContourExtractionConfig, ContourExtractionStage
from .contrast import ContrastConfig, ContrastEnhancementStage
from .crop_filter import CropSizeConfig, CropSizeFilteringStage
from .crop_objects import ObjectCrop, ObjectCroppingConfig, ObjectCroppingStage
from .edge_detection import EdgeDetectionConfig, EdgeDetectionStage
from .morphology import MorphologicalProcessingStage, MorphologyConfig
from .noise_reduction import NoiseReductionConfig, NoiseReductionStage
from .threshold import ThresholdConfig, ThresholdStage

Image = NDArray[np.uint8]
Contour = NDArray[np.int32]


class ProcessingStage(Protocol):
    """Common callable contract used by independently configured stages."""

    def process(self, data: Any, config: Any) -> Any: ...


@dataclass
class PreprocessingConfig:
    """Complete configuration for every stage of the canonical pipeline."""

    noise_method: str = "Bilateral Filter"
    noise_kernel: int = 5
    gaussian_sigma: float = 1.0
    bilateral_color_sigma: float = 50.0
    bilateral_space_sigma: float = 50.0
    border_type: str = "reflect101"
    contrast_method: str = "CLAHE"
    clip_limit: float = 2.0
    tile_grid_size: int = 8
    color_space: str = "Grayscale"
    channel: str = "All"
    threshold_method: str = "Otsu"
    threshold_value: int = 127
    block_size: int = 21
    threshold_c: float = 4.0
    invert: bool = False
    opening: bool = True
    closing: bool = True
    erosion: bool = False
    dilation: bool = False
    kernel_shape: str = "Ellipse"
    kernel_size: int = 5
    iterations: int = 1
    edge_method: str = "None"
    canny_low: int = 60
    canny_high: int = 150
    sobel_kernel: int = 3
    contour_mode: str = "External"
    min_area: float = 100.0
    max_area: float = 0.0
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float = 100.0
    min_solidity: float = 0.0
    min_circularity: float = 0.0
    min_crop_width: int = 1
    min_crop_height: int = 1
    max_crop_width: int = 4096
    max_crop_height: int = 4096
    crop_padding: int = 0


@dataclass
class StageRecord:
    """One stage's output, runtime, and effective parameters."""

    name: str
    image: Image
    elapsed_ms: float
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessingResult:
    """Structured output with every intermediate and accepted object crop."""

    original: Image
    stages: dict[str, StageRecord]
    contours: list[Contour]
    filtered_contours: list[Contour]
    rejected_contours: list[ContourRejection]
    crops: list[ObjectCrop]
    metadata: dict[str, Any]
    geometric_contours: list[FilteredContour]
    crop_filter_statistics: dict[str, int]

    @property
    def final_objects(self) -> list[ObjectCrop]:
        """Return accepted crops as the final pipeline objects."""
        return self.crops

    @property
    def final_output(self) -> list[ObjectCrop]:
        """Alias for the final accepted preprocessed objects."""
        return self.crops


class PreprocessingPipeline:
    """Run all configured stages in the project's canonical order."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        self.noise_stage = NoiseReductionStage()
        self.contrast_stage = ContrastEnhancementStage()
        self.color_stage = ColorSpaceConversionStage()
        self.threshold_stage = ThresholdStage()
        self.morphology_stage = MorphologicalProcessingStage()
        self.edge_stage = EdgeDetectionStage()
        self.contour_stage = ContourExtractionStage()
        self.contour_filter_stage = ContourFilteringStage()
        self.crop_filter_stage = CropSizeFilteringStage()
        self.crop_stage = ObjectCroppingStage()

    def process(self, rgb: Image) -> PreprocessingResult:
        """Execute the full workflow and retain every stage output and metric."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise ValueError("rgb must be a non-empty uint8 RGB image")
        c = self.config
        original = rgb.copy()
        records: dict[str, StageRecord] = {}

        def run(name: str, operation: Any, image: Image, parameters: dict[str, Any]) -> Image:
            start = perf_counter()
            output = operation()
            records[name] = StageRecord(name, output, (perf_counter() - start) * 1000, parameters)
            return output

        records["Original Image"] = StageRecord("Original Image", original, 0.0, {})
        denoised = run(
            "Noise Reduction",
            lambda: self.noise_stage.process(
                original,
                NoiseReductionConfig(
                    c.noise_method,
                    c.noise_kernel,
                    c.gaussian_sigma,
                    c.bilateral_color_sigma,
                    c.bilateral_space_sigma,
                    c.border_type,
                ),
            ),
            original,
            {
                "method": c.noise_method,
                "kernel": c.noise_kernel,
                "gaussian_sigma": c.gaussian_sigma,
                "bilateral_color_sigma": c.bilateral_color_sigma,
                "bilateral_space_sigma": c.bilateral_space_sigma,
                "border_type": c.border_type,
            },
        )
        enhanced = run(
            "Contrast Enhancement",
            lambda: self.contrast_stage.process(
                denoised, ContrastConfig(c.contrast_method, c.clip_limit, c.tile_grid_size)
            ),
            denoised,
            {
                "method": c.contrast_method,
                "clip_limit": c.clip_limit,
                "tile_grid_size": c.tile_grid_size,
            },
        )
        converted = run(
            "Color Space",
            lambda: self.color_stage.process(enhanced, ColorSpaceConfig(c.color_space, c.channel)),
            enhanced,
            {"color_space": c.color_space, "channel": c.channel},
        )
        threshold_config = ThresholdConfig(
            c.threshold_method,
            c.threshold_value,
            c.block_size,
            c.threshold_c,
            c.invert,
            c.color_space,
        )
        threshold = run(
            "Threshold",
            lambda: self.threshold_stage.process(converted, threshold_config),
            converted,
            {
                "method": c.threshold_method,
                "value": c.threshold_value,
                "block_size": c.block_size,
                "constant_c": c.threshold_c,
                "inverse": c.invert,
                "color_space": c.color_space,
            },
        )
        morphology_config = MorphologyConfig(
            c.opening, c.closing, c.erosion, c.dilation, c.kernel_shape, c.kernel_size, c.iterations
        )
        mask = run(
            "Morphology",
            lambda: self.morphology_stage.process(threshold, morphology_config),
            threshold,
            asdict(morphology_config),
        )
        edge_config = EdgeDetectionConfig(c.edge_method, c.canny_low, c.canny_high, c.sobel_kernel)
        edges = run(
            "Edge Detection",
            lambda: self.edge_stage.process(mask, edge_config),
            mask,
            asdict(edge_config),
        )
        contour_input = mask if c.edge_method == "None" else edges
        extraction_config = ContourExtractionConfig(c.contour_mode)
        start = perf_counter()
        contours = self.contour_stage.process(contour_input, extraction_config)
        records["Contours"] = StageRecord(
            "Contours",
            self.contour_stage.draw(original, contours, (255, 128, 0)),
            (perf_counter() - start) * 1000,
            {"retrieval": c.contour_mode, "count": len(contours)},
        )
        filter_config = ContourFilterConfig(
            c.min_area,
            c.max_area,
            c.min_aspect_ratio,
            c.max_aspect_ratio,
            c.min_solidity,
            c.min_circularity,
        )
        start = perf_counter()
        geometry = self.contour_filter_stage.process(contours, filter_config)
        geometric_view = original.copy()
        for item in geometry.accepted:
            cv2.drawContours(geometric_view, [item.contour], -1, (0, 255, 0), 2)
        for item in geometry.rejected:
            cv2.drawContours(geometric_view, [contours[item.contour_index]], -1, (255, 0, 0), 2)
        records["Filtered Contours"] = StageRecord(
            "Filtered Contours",
            geometric_view,
            (perf_counter() - start) * 1000,
            {
                **asdict(filter_config),
                "accepted": len(geometry.accepted),
                "rejected": len(geometry.rejected),
            },
        )
        crop_config = CropSizeConfig(
            c.min_crop_width, c.min_crop_height, c.max_crop_width, c.max_crop_height
        )
        start = perf_counter()
        size = self.crop_filter_stage.process(geometry.accepted, crop_config)
        crop_rejections = [
            ContourRejection(
                geometry.accepted[item.contour_index].source_index, item.bbox, item.reasons
            )
            for item in size.rejected
        ]
        rejected = [*geometry.rejected, *crop_rejections]
        accepted_contours = [item.contour for item in size.accepted]
        filtered_view = original.copy()
        for item in size.accepted:
            cv2.drawContours(filtered_view, [item.contour], -1, (0, 255, 0), 2)
            x, y, width, height = item.bbox
            cv2.rectangle(filtered_view, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2)
        labels = {
            "Width below minimum threshold": "W < min",
            "Height below minimum threshold": "H < min",
            "Width above maximum threshold": "W > max",
            "Height above maximum threshold": "H > max",
        }
        for item in rejected:
            cv2.drawContours(filtered_view, [contours[item.contour_index]], -1, (255, 0, 0), 2)
            if item.reasons != ("Failed contour filtering",):
                x, y, _, _ = item.bbox
                text = ", ".join(labels.get(reason, reason) for reason in item.reasons)
                cv2.putText(
                    filtered_view,
                    text,
                    (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
        records["Crop Size Filtering"] = StageRecord(
            "Crop Size Filtering",
            filtered_view,
            (perf_counter() - start) * 1000,
            {
                **asdict(crop_config),
                "geometric_pass": len(geometry.accepted),
                "accepted": len(size.accepted),
                "rejected": len(size.rejected),
            },
        )
        crop_config_obj = ObjectCroppingConfig(c.crop_padding)
        start = perf_counter()
        crops = self.crop_stage.process(original, size.accepted, crop_config_obj)
        crop_view = original.copy()
        for crop in crops:
            x, y, width, height = (
                crop.metadata.bbox_x,
                crop.metadata.bbox_y,
                crop.metadata.bbox_width,
                crop.metadata.bbox_height,
            )
            cv2.rectangle(crop_view, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2)
        records["Object Cropping"] = StageRecord(
            "Object Cropping",
            crop_view,
            (perf_counter() - start) * 1000,
            {"padding": c.crop_padding, "objects": len(crops)},
        )
        statistics = {
            "total_contours": len(contours),
            "passed_geometric_filter": len(geometry.accepted),
            "rejected_by_min_width": size.rejected_by_min_width,
            "rejected_by_min_height": size.rejected_by_min_height,
            "rejected_by_max_width": size.rejected_by_max_width,
            "rejected_by_max_height": size.rejected_by_max_height,
            "failed_contour_filter": len(geometry.rejected),
            "final_accepted_contours": len(size.accepted),
            "accepted_crops": len(crops),
        }
        metadata = {
            "image_shape": list(original.shape),
            **statistics,
            "crop_size_constraints": asdict(crop_config),
            "rejected_contours": [
                {
                    "contour_index": item.contour_index,
                    "bbox": list(item.bbox),
                    "reasons": list(item.reasons),
                }
                for item in rejected
            ],
        }
        return PreprocessingResult(
            original,
            records,
            contours,
            accepted_contours,
            rejected,
            crops,
            metadata,
            geometry.accepted,
            statistics,
        )


# Names retained for applications that used the earlier workbench API.
WorkbenchConfig = PreprocessingConfig
WorkbenchResult = PreprocessingResult
PreprocessingWorkbench = PreprocessingPipeline
