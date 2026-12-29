"""Tests for RGB crop extraction, metadata, padding, and image saving."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.segmentation.bounding_boxes import extract_bounding_boxes
from src.segmentation.crop_objects import (
    create_contact_sheet,
    crop_objects,
    crop_single_object,
    draw_crop_regions,
    generate_crop_metadata,
    save_crops,
)


@pytest.fixture
def rgb() -> np.ndarray:
    y, x = np.indices((40, 60))
    return np.dstack((x * 3 % 256, y * 5 % 256, (x + y) * 2 % 256)).astype(np.uint8)


def _box(image: np.ndarray, x: int, y: int, width: int, height: int):
    contour = np.array(
        [[[x, y]], [[x + width - 1, y]], [[x + width - 1, y + height - 1]],
         [[x, y + height - 1]]],
        dtype=np.int32,
    )
    return extract_bounding_boxes(image, [contour])[0]


def test_single_crop_preserves_rgb_values_and_source(rgb: np.ndarray) -> None:
    box = _box(rgb, 7, 9, 12, 10)
    original = rgb.copy()
    result = crop_single_object(rgb, box)

    np.testing.assert_array_equal(result.image, rgb[9:19, 7:19])
    np.testing.assert_array_equal(rgb, original)
    assert result.image.shape == (10, 12, 3)
    assert result.metadata.object_id == box.box_id
    assert result.metadata.crop_center == (13.0, 14.0)
    assert result.metadata.original_image_width == 60
    assert result.metadata.original_image_height == 40


def test_multiple_crops_match_their_boxes(rgb: np.ndarray) -> None:
    boxes = [_box(rgb, 2, 3, 8, 9), _box(rgb, 35, 20, 15, 12)]
    results = crop_objects(rgb, boxes)
    assert len(results) == 2
    for result, box in zip(results, boxes, strict=True):
        np.testing.assert_array_equal(
            result.image,
            rgb[box.y : box.y + box.height, box.x : box.x + box.width],
        )


def test_boxes_touching_borders_and_padding_are_clipped(rgb: np.ndarray) -> None:
    box = _box(rgb, 0, 0, 6, 5)
    crop = crop_single_object(rgb, box, padding_enabled=True, padding_size=4)
    assert crop.metadata.crop_x == 0
    assert crop.metadata.crop_y == 0
    assert crop.image.shape == (9, 10, 3)
    np.testing.assert_array_equal(crop.image, rgb[0:9, 0:10])


def test_padding_can_reject_out_of_bounds_when_clipping_disabled(rgb: np.ndarray) -> None:
    box = _box(rgb, 0, 0, 6, 5)
    with pytest.raises(ValueError, match="auto_clip is disabled"):
        crop_single_object(
            rgb,
            box,
            padding_enabled=True,
            padding_size=2,
            auto_clip=False,
        )


def test_empty_box_list_returns_no_crops(rgb: np.ndarray) -> None:
    assert crop_objects(rgb, []) == []


def test_invalid_boxes_and_images_are_rejected(rgb: np.ndarray) -> None:
    with pytest.raises(ValueError, match="empty"):
        crop_objects(np.empty((0, 60, 3), dtype=np.uint8), [])
    with pytest.raises(ValueError, match="RGB shape"):
        crop_objects(np.zeros((40, 60), dtype=np.uint8), [])
    valid = _box(rgb, 2, 2, 10, 10)
    with pytest.raises(ValueError, match="within the image bounds"):
        crop_single_object(rgb, replace(valid, x=55, width=10))
    with pytest.raises(TypeError, match="BoundingBox"):
        crop_objects(rgb, [object()])  # type: ignore[list-item]


def test_metadata_can_be_generated_with_filename_and_timestamp(rgb: np.ndarray) -> None:
    box = _box(rgb, 5, 6, 9, 10)
    metadata = generate_crop_metadata(
        box,
        image_shape=rgb.shape[:2],
        crop_rect=(3, 4, 13, 14),
        filename="object_0001.png",
        include_timestamp=True,
    )
    assert metadata.filename == "object_0001.png"
    assert metadata.timestamp is not None
    assert metadata.crop_center == (9.5, 11.0)
    assert metadata.bounding_box_area == 90


def test_save_crops_uses_png_losslessly_and_updates_metadata(
    rgb: np.ndarray, tmp_path
) -> None:
    box = _box(rgb, 7, 9, 12, 10)
    crops = crop_objects(rgb, [box])
    saved = save_crops(crops, tmp_path, image_format="png", png_compression=1)
    assert saved[0].metadata.filename == "object_0001.png"
    decoded = cv2.cvtColor(
        cv2.imread(str(tmp_path / "object_0001.png"), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    np.testing.assert_array_equal(decoded, crops[0].image)


def test_crop_objects_can_save_jpeg(rgb: np.ndarray, tmp_path) -> None:
    box = _box(rgb, 7, 9, 12, 10)
    results = crop_objects(
        rgb,
        [box],
        output_dir=tmp_path,
        image_format="jpeg",
        jpeg_quality=90,
    )
    assert results[0].metadata.filename == "object_0001.jpg"
    assert (tmp_path / "object_0001.jpg").is_file()


def test_crop_visualization_helpers(rgb: np.ndarray) -> None:
    crops = crop_objects(rgb, [_box(rgb, 5, 6, 12, 10), _box(rgb, 35, 20, 10, 8)])
    original = rgb.copy()
    annotated = draw_crop_regions(rgb, crops)
    sheet = create_contact_sheet(crops, columns=2)
    np.testing.assert_array_equal(rgb, original)
    assert annotated.shape == rgb.shape
    assert sheet.ndim == 3 and sheet.shape[2] == 3
    assert create_contact_sheet([]).shape == (1, 1, 3)


def test_invalid_padding_and_saving_options(rgb: np.ndarray, tmp_path) -> None:
    box = _box(rgb, 5, 6, 12, 10)
    with pytest.raises(ValueError, match="padding_size"):
        crop_single_object(rgb, box, padding_size=-1)
    with pytest.raises(ValueError, match="image_format"):
        crop_objects(rgb, [box], output_dir=tmp_path, image_format="tiff")
    with pytest.raises(ValueError, match="filename_template"):
        save_crops(crop_objects(rgb, [box]), tmp_path, filename_template="../{object_id}.png")
