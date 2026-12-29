"""Tests for RGB crop validation, standardization, export, and statistics."""

import cv2
import numpy as np
import pytest

from src.classification.rgb_crop_dataset import (
    CropInput,
    create_crop_grid,
    export_metadata,
    generate_dataset_statistics,
    prepare_rgb_crops,
    resize_crop,
    validate_crop,
)


def _image(height: int, width: int, value: int = 20) -> np.ndarray:
    result = np.full((height, width, 3), value, dtype=np.uint8)
    result[:, :, 1] = min(value + 30, 255)
    result[:, :, 2] = min(value + 80, 255)
    return result


def test_validate_single_crop_and_prepare_preserves_pixels() -> None:
    image = _image(12, 20)
    assert validate_crop(image) is image
    dataset = prepare_rgb_crops([image])
    assert len(dataset.crops) == 1
    np.testing.assert_array_equal(dataset.crops[0].image, image)
    assert dataset.crops[0].metadata.crop_width == 20
    assert dataset.crops[0].metadata.crop_height == 12


def test_multiple_crops_receive_metadata_and_detect_duplicates() -> None:
    first = _image(8, 10, value=5)
    second = _image(16, 6, value=90)
    dataset = prepare_rgb_crops([first, second, first.copy()])
    assert [crop.metadata.object_id for crop in dataset.crops] == [0, 1, 2]
    assert dataset.duplicate_crop_count == 1
    assert dataset.crops[2].metadata.duplicate_of == 0
    assert dataset.crops[0].metadata.crop_filename == "image_0001.png"


def test_empty_crop_list_is_supported() -> None:
    dataset = prepare_rgb_crops([])
    stats = generate_dataset_statistics(dataset)
    assert stats.crop_count == 0
    assert stats.invalid_crop_count == 0
    assert stats.minimum_crop_size is None
    assert stats.average_aspect_ratio is None


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.empty((0, 4, 3), dtype=np.uint8), "empty"),
        (np.zeros((10, 10), dtype=np.uint8), "RGB dimensions"),
        (np.zeros((10, 10, 4), dtype=np.uint8), "RGB dimensions"),
        (np.zeros((10, 10, 3), dtype=np.float32), "uint8"),
    ],
)
def test_invalid_crops_are_logged_and_counted(
    image: np.ndarray, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    dataset = prepare_rgb_crops([image])
    assert dataset.invalid_crop_count == 1
    assert dataset.crops == ()
    assert "Skipping invalid crop" in caplog.text
    with pytest.raises((TypeError, ValueError), match=message):
        validate_crop(image)


def test_corrupted_image_path_is_skipped(tmp_path) -> None:
    missing = tmp_path / "missing.png"
    dataset = prepare_rgb_crops([missing])
    assert dataset.invalid_crop_count == 1

    gray_path = tmp_path / "grayscale.png"
    cv2.imwrite(str(gray_path), np.zeros((8, 8), dtype=np.uint8))
    gray_dataset = prepare_rgb_crops([gray_path])
    assert gray_dataset.invalid_crop_count == 1


def test_resize_preserves_aspect_ratio_and_can_letterbox() -> None:
    image = _image(10, 20)
    fitted = resize_crop(image, (20, 20), preserve_aspect_ratio=True)
    assert fitted.shape == (10, 20, 3)
    letterboxed = resize_crop(image, (30, 30), preserve_aspect_ratio=True, letterbox=True)
    assert letterboxed.shape == (30, 30, 3)
    assert np.all(letterboxed[0] == 0)


def test_resize_without_aspect_preservation_uses_exact_size() -> None:
    image = _image(10, 20)
    resized = resize_crop(image, (32, 18), preserve_aspect_ratio=False)
    assert resized.shape == (18, 32, 3)


def test_crop_input_metadata_and_timestamp() -> None:
    dataset = prepare_rgb_crops(
        [
            CropInput(
                _image(12, 13),
                object_id=7,
                original_image_filename="source.png",
                crop_filename="waste_7.png",
                bounding_box=(2, 3, 13, 12),
                original_image_dimensions=(100, 80),
                class_label="plastic",
            )
        ],
        include_timestamp=True,
    )
    metadata = dataset.crops[0].metadata
    assert metadata.object_id == 7
    assert metadata.original_image_filename == "source.png"
    assert metadata.crop_filename == "waste_7.png"
    assert metadata.bounding_box == (2, 3, 13, 12)
    assert metadata.original_image_dimensions == (100, 80)
    assert metadata.class_label == "plastic"
    assert metadata.timestamp is not None


def test_dataset_export_writes_images_metadata_manifest_and_statistics(
    tmp_path,
) -> None:
    first = _image(10, 12, 45)
    dataset = prepare_rgb_crops(
        [first, _image(8, 16, 100)],
        output_size=(16, 16),
        preserve_aspect_ratio=True,
        letterbox=True,
        output_dir=tmp_path / "dataset",
    )
    assert (tmp_path / "dataset/crops/image_0001.png").is_file()
    assert (tmp_path / "dataset/metadata/crops.csv").is_file()
    assert (tmp_path / "dataset/metadata/crops.json").is_file()
    assert (tmp_path / "dataset/metadata/image_manifest.json").is_file()
    assert (tmp_path / "dataset/metadata/dataset_statistics.json").is_file()
    assert dataset.crops[0].image.shape == (16, 16, 3)
    assert dataset.crops[0].metadata.crop_filename == "image_0001.png"


def test_export_metadata_can_write_csv_and_json(tmp_path) -> None:
    dataset = prepare_rgb_crops([_image(5, 7)])
    csv_path = export_metadata(dataset.crops, tmp_path / "metadata.csv")
    json_path = export_metadata(dataset.crops, tmp_path / "metadata.json")
    assert csv_path.is_file()
    assert json_path.is_file()


def test_statistics_cover_sizes_ratios_invalid_and_duplicates() -> None:
    image_a = _image(10, 20)
    image_b = _image(20, 10, value=90)
    dataset = prepare_rgb_crops(
        [image_a, image_b, image_a.copy(), np.empty((0, 2, 3), dtype=np.uint8)]
    )
    stats = generate_dataset_statistics(dataset)
    assert stats.crop_count == 3
    assert stats.invalid_crop_count == 1
    assert stats.duplicate_crop_count == 1
    assert stats.average_crop_size == (50 / 3, 40 / 3)
    assert stats.minimum_crop_size == (10, 10)
    assert stats.maximum_crop_size == (20, 20)
    assert stats.average_aspect_ratio == pytest.approx(1.5)


def test_image_grid_is_created_without_mutating_crops() -> None:
    dataset = prepare_rgb_crops([_image(8, 12), _image(15, 7, value=100)])
    originals = [crop.image.copy() for crop in dataset.crops]
    grid = create_crop_grid(dataset.crops, columns=2, cell_size=(32, 24))
    assert grid.shape == (24, 64, 3)
    for crop, original in zip(dataset.crops, originals, strict=True):
        np.testing.assert_array_equal(crop.image, original)


def test_invalid_configuration_can_raise_immediately() -> None:
    with pytest.raises(ValueError, match="invalid crop"):
        prepare_rgb_crops([np.zeros((4, 4), dtype=np.uint8)], skip_invalid=False)
    with pytest.raises(ValueError, match="output_size"):
        prepare_rgb_crops([], output_size=(0, 10))

