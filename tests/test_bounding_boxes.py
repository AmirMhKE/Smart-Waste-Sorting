"""Tests for axis-aligned and rotated bounding-box extraction."""

import cv2
import numpy as np
import pytest

from src.segmentation.bounding_boxes import (
    BoundingBox,
    compute_box_statistics,
    draw_bounding_boxes,
    draw_rotated_boxes,
    extract_bounding_boxes,
    filter_bounding_boxes,
)
from src.segmentation.contour_detection import detect_contours


@pytest.fixture
def rgb() -> np.ndarray:
    return np.zeros((120, 160, 3), dtype=np.uint8)


def _rectangle_contour(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    return np.array(
        [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32
    )


def test_single_box_statistics_and_associated_contour(rgb: np.ndarray) -> None:
    contour = _rectangle_contour(20, 30, 69, 79)
    boxes = extract_bounding_boxes(rgb, [contour])

    assert len(boxes) == 1
    box = boxes[0]
    assert isinstance(box, BoundingBox)
    assert box.box_id == 0
    assert box.rect == (20, 30, 50, 50)
    assert box.area == box.bounding_box_area == 2500
    assert box.center == (45.0, 55.0)
    assert box.aspect_ratio == 1.0
    assert box.contour_area == 2401
    assert box.fill_ratio == pytest.approx(2401 / 2500)
    np.testing.assert_array_equal(box.contour, contour)


def test_multiple_boxes_get_contiguous_ids(rgb: np.ndarray) -> None:
    contours = [_rectangle_contour(2, 3, 10, 11), _rectangle_contour(50, 60, 80, 90)]
    boxes = extract_bounding_boxes(rgb, contours)
    assert [box.box_id for box in boxes] == [0, 1]
    assert [box.rect for box in boxes] == [(2, 3, 9, 9), (50, 60, 31, 31)]


def test_object_touching_image_border_is_valid() -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    contour = _rectangle_contour(0, 0, 29, 19)
    box = extract_bounding_boxes(image, [contour])[0]
    assert box.rect == (0, 0, 30, 20)


def test_small_and_large_boxes_can_be_filtered(rgb: np.ndarray) -> None:
    contours = [_rectangle_contour(1, 1, 3, 3), _rectangle_contour(10, 10, 100, 100)]
    boxes = extract_bounding_boxes(rgb, contours, min_area=10, max_area=5000)
    assert len(boxes) == 0
    boxes = extract_bounding_boxes(rgb, contours, min_area=10)
    assert len(boxes) == 1
    assert boxes[0].width == 91


def test_rotated_geometry_is_optional_and_available(rgb: np.ndarray) -> None:
    rectangle = ((70.0, 50.0), (60.0, 18.0), 32.0)
    corners = np.rint(cv2.boxPoints(rectangle)).astype(np.int32)
    contour = cv2.convexHull(corners.reshape((-1, 1, 2)))
    axis_box = compute_box_statistics(contour)
    rotated_box = compute_box_statistics(contour, include_rotated=True)
    assert axis_box.rotated_corners is None
    assert rotated_box.rotation_angle is not None
    assert len(rotated_box.rotated_corners or ()) == 4
    assert rotated_box.rotated_width is not None and rotated_box.rotated_width > 0
    assert rotated_box.rotated_height is not None and rotated_box.rotated_height > 0
    assert len(extract_bounding_boxes(rgb, [contour], include_rotated=True)) == 1


def test_filter_bounding_boxes_by_size_area_and_ratio(rgb: np.ndarray) -> None:
    contours = [_rectangle_contour(5, 5, 24, 24), _rectangle_contour(40, 5, 100, 20)]
    boxes = extract_bounding_boxes(rgb, contours)
    assert len(filter_bounding_boxes(boxes, min_width=30)) == 1
    assert len(filter_bounding_boxes(boxes, min_height=10, min_area=500)) == 1
    assert len(filter_bounding_boxes(boxes, aspect_ratio_range=(0.5, 1.5))) == 1


def test_empty_contour_collection_returns_empty(rgb: np.ndarray) -> None:
    assert extract_bounding_boxes(rgb, []) == []


def test_invalid_image_and_contours_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_bounding_boxes(np.empty((0, 10, 3), dtype=np.uint8), [])
    with pytest.raises(ValueError, match="RGB shape"):
        extract_bounding_boxes(np.zeros((10, 10), dtype=np.uint8), [])
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="non-empty shape"):
        extract_bounding_boxes(rgb, [np.empty((0, 1, 2), dtype=np.int32)])
    with pytest.raises(ValueError, match="within.*bounds"):
        extract_bounding_boxes(rgb, [_rectangle_contour(2, 2, 25, 25)])


def test_visualizations_do_not_mutate_original(rgb: np.ndarray) -> None:
    contour = _rectangle_contour(20, 20, 60, 70)
    boxes = extract_bounding_boxes(rgb, [contour], include_rotated=True)
    original = rgb.copy()
    axis_view = draw_bounding_boxes(rgb, boxes)
    rotated_view = draw_rotated_boxes(rgb, boxes)
    np.testing.assert_array_equal(rgb, original)
    assert np.any(axis_view != original)
    assert np.any(rotated_view != original)


def test_can_extract_from_contour_stage_output(rgb: np.ndarray) -> None:
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.rectangle(mask, (12, 15), (45, 55), 255, -1)
    boxes = extract_bounding_boxes(rgb, detect_contours(mask))
    assert boxes[0].rect == (12, 15, 34, 41)


def test_invalid_filter_configuration(rgb: np.ndarray) -> None:
    with pytest.raises(ValueError, match="max_area"):
        extract_bounding_boxes(rgb, [], min_area=20, max_area=10)
    with pytest.raises(ValueError, match="aspect_ratio_range"):
        extract_bounding_boxes(rgb, [], aspect_ratio_range=(2.0, 1.0))
