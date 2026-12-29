"""Tests for contour detection, geometry, filtering, and drawing."""

import cv2
import numpy as np
import pytest

from src.segmentation.contour_detection import (
    ContourDetectionConfig,
    compute_contour_statistics,
    detect_contours,
    draw_contour_labels,
    draw_contours,
    filter_contours,
)


@pytest.fixture
def one_object() -> np.ndarray:
    image = np.zeros((100, 120), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (70, 70), 255, -1)
    return image


def test_single_object_detection_and_statistics(one_object: np.ndarray) -> None:
    contours = detect_contours(one_object)
    assert len(contours) == 1
    stats = compute_contour_statistics(contours[0])
    assert stats.area == 2500
    assert stats.perimeter > 0
    assert stats.bounding_rect == (20, 20, 51, 51)
    assert stats.centroid == (45.0, 45.0)
    assert stats.aspect_ratio == pytest.approx(1.0)
    assert stats.extent > 0
    assert stats.solidity == pytest.approx(1.0)
    assert stats.convex_hull.ndim == 3


def test_multiple_and_touching_objects(one_object: np.ndarray) -> None:
    multiple = one_object.copy()
    cv2.rectangle(multiple, (85, 20), (110, 50), 255, -1)
    assert len(detect_contours(multiple)) == 2

    touching = np.zeros_like(one_object)
    cv2.rectangle(touching, (10, 10), (40, 40), 255, -1)
    cv2.rectangle(touching, (40, 10), (70, 40), 255, -1)
    assert len(detect_contours(touching)) == 1


def test_small_noise_can_be_filtered(one_object: np.ndarray) -> None:
    noisy = one_object.copy()
    cv2.circle(noisy, (95, 80), 2, 255, -1)
    contours = detect_contours(noisy)
    assert len(contours) == 2
    assert len(filter_contours(contours, min_area=100)) == 1


@pytest.mark.parametrize(
    "mode", [cv2.RETR_EXTERNAL, cv2.RETR_LIST, cv2.RETR_TREE, cv2.RETR_CCOMP]
)
@pytest.mark.parametrize(
    "method",
    [
        cv2.CHAIN_APPROX_SIMPLE,
        cv2.CHAIN_APPROX_NONE,
        cv2.CHAIN_APPROX_TC89_L1,
        cv2.CHAIN_APPROX_TC89_KCOS,
    ],
)
def test_supported_modes(one_object: np.ndarray, mode: int, method: int) -> None:
    contours = detect_contours(
        one_object,
        retrieval_mode=mode,
        approximation_method=method,
    )
    assert len(contours) == 1


def test_retrieval_mode_preserves_hole_contour() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (70, 70), 255, -1)
    cv2.rectangle(image, (30, 30), (50, 50), 0, -1)
    assert len(detect_contours(image, retrieval_mode=cv2.RETR_EXTERNAL)) == 1
    assert len(detect_contours(image, retrieval_mode=cv2.RETR_TREE)) == 2


def test_filter_area_dimensions_aspect_and_solidity() -> None:
    image = np.zeros((100, 140), dtype=np.uint8)
    cv2.rectangle(image, (5, 10), (34, 39), 255, -1)
    cv2.rectangle(image, (50, 10), (125, 25), 255, -1)
    contours = detect_contours(image)
    assert len(filter_contours(contours, min_area=500)) == 2
    assert len(filter_contours(contours, min_width=50)) == 1
    assert len(filter_contours(contours, aspect_ratio_range=(0.5, 1.5))) == 1
    assert len(filter_contours(contours, solidity_range=(0.9, 1.0))) == 2


def test_draw_helpers_return_annotations_without_mutating_rgb(one_object: np.ndarray) -> None:
    source = np.dstack([one_object, one_object, one_object])
    contours = detect_contours(one_object)
    original = source.copy()
    outlined = draw_contours(source, contours)
    labeled = draw_contour_labels(source, contours)
    np.testing.assert_array_equal(source, original)
    assert outlined.shape == source.shape
    assert labeled.shape == source.shape
    assert np.any(labeled != source)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (np.empty((0, 2), dtype=np.uint8), ValueError),
        (np.zeros((10, 10, 3), dtype=np.uint8), ValueError),
        (np.zeros((10, 10), dtype=np.float32), TypeError),
        (np.ones((10, 10), dtype=np.uint8), ValueError),
    ],
)
def test_invalid_masks_are_rejected(image: np.ndarray, error: type[Exception]) -> None:
    with pytest.raises(error):
        detect_contours(image)


def test_invalid_configuration_and_filter_bounds(one_object: np.ndarray) -> None:
    with pytest.raises(ValueError, match="retrieval mode"):
        ContourDetectionConfig(retrieval_mode=99)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="approximation"):
        ContourDetectionConfig(approximation_method=99)  # type: ignore[arg-type]
    contours = detect_contours(one_object)
    with pytest.raises(ValueError, match="max_area"):
        filter_contours(contours, min_area=100, max_area=20)
    with pytest.raises(ValueError, match="aspect_ratio_range"):
        filter_contours(contours, aspect_ratio_range=(2.0, 1.0))
