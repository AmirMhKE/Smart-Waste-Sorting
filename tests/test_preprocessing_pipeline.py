"""Integration coverage for the canonical modular preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from src.preprocessing.color_space import ColorSpaceConfig, ColorSpaceConversionStage
from src.preprocessing.contour_filter import ContourFilterConfig, ContourFilteringStage
from src.preprocessing.contours import ContourExtractionConfig, ContourExtractionStage
from src.preprocessing.contrast import ContrastConfig, ContrastEnhancementStage
from src.preprocessing.crop_filter import CropSizeConfig, CropSizeFilteringStage
from src.preprocessing.edge_detection import EdgeDetectionConfig, EdgeDetectionStage
from src.preprocessing.morphology import MorphologicalProcessingStage, MorphologyConfig
from src.preprocessing.noise_reduction import NoiseReductionConfig, NoiseReductionStage
from src.preprocessing.pipeline import PreprocessingConfig, PreprocessingPipeline
from src.preprocessing.threshold import ThresholdConfig, ThresholdStage
from src.utils.config import load_preprocessing_config


def test_independent_stages_accept_and_return_expected_arrays() -> None:
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[10:30, 15:45] = 200
    assert np.array_equal(NoiseReductionStage().process(rgb, NoiseReductionConfig("None")), rgb)
    assert np.array_equal(ContrastEnhancementStage().process(rgb, ContrastConfig("None")), rgb)
    gray = ColorSpaceConversionStage().process(rgb, ColorSpaceConfig("Grayscale"))
    mask = ThresholdStage().process(gray, ThresholdConfig("Manual Binary", 100))
    cleaned = MorphologicalProcessingStage().process(
        mask, MorphologyConfig(False, False, False, False)
    )
    edges = EdgeDetectionStage().process(cleaned, EdgeDetectionConfig("Canny", 20, 80))
    contours = ContourExtractionStage().process(cleaned, ContourExtractionConfig("External"))
    assert gray.shape == mask.shape == cleaned.shape == edges.shape == (40, 60)
    assert len(contours) == 1


def test_filter_stages_report_size_rejections() -> None:
    contour = np.array([[[2, 2]], [[22, 2]], [[22, 12]], [[2, 12]]], dtype=np.int32)
    geometry = ContourFilteringStage().process([contour], ContourFilterConfig(min_area=1))
    size = CropSizeFilteringStage().process(
        geometry.accepted,
        CropSizeConfig(min_crop_width=30, min_crop_height=1, max_crop_width=50, max_crop_height=50),
    )
    assert not size.accepted
    assert size.rejected_by_min_width == 1
    assert size.rejected[0].reasons == ("Width below minimum threshold",)


def test_pipeline_preserves_all_stages_and_crops_only_accepted_objects() -> None:
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    rgb[15:65, 20:80] = (180, 90, 30)
    config = PreprocessingConfig(
        noise_method="None",
        contrast_method="None",
        threshold_method="Manual Binary",
        threshold_value=50,
        opening=False,
        closing=False,
        min_area=20,
        min_crop_width=1,
        min_crop_height=1,
        max_crop_width=200,
        max_crop_height=200,
    )
    result = PreprocessingPipeline(config).process(rgb)
    assert "Noise Reduction" in result.stages
    assert "Crop Size Filtering" in result.stages
    assert "Object Cropping" in result.stages
    assert result.metadata["total_contours"] == 1
    assert result.metadata["accepted_crops"] == 1
    assert np.array_equal(result.crops[0].image[10, 10], rgb[25, 30])


def test_yaml_defaults_create_pipeline_configuration() -> None:
    config = load_preprocessing_config()
    assert config == PreprocessingConfig()
