"""Tests for the localization-only adaptive threshold stage."""

import cv2
import numpy as np
import pytest

from src.preprocessing.adaptive_gaussian_threshold import (
    AdaptiveGaussianThreshold,
    adaptive_gaussian_threshold,
)


def _illumination_scene() -> np.ndarray:
    y, x = np.indices((96, 128))
    background = np.clip(65 + x * 0.8 + y * 0.35, 0, 255).astype(np.uint8)
    background[25:70, 38:88] = np.clip(background[25:70, 38:88].astype(int) + 60, 0, 255)
    return background


def test_threshold_grayscale_and_rgb_are_supported() -> None:
    gray = _illumination_scene()
    rgb = np.dstack((gray, gray, gray))
    operation = AdaptiveGaussianThreshold(block_size=15, c=3)

    gray_result = operation.apply(gray)
    rgb_result = operation.apply(rgb)

    assert gray_result.shape == gray.shape
    assert gray_result.dtype == np.uint8
    np.testing.assert_array_equal(gray_result, rgb_result)
    assert set(np.unique(gray_result)).issubset({0, 255})


def test_inverse_threshold_has_opposite_polarity() -> None:
    gray = _illumination_scene()
    direct = adaptive_gaussian_threshold(gray, block_size=15, c=3)
    inverse = adaptive_gaussian_threshold(
        gray, block_size=15, c=3, threshold_type=cv2.THRESH_BINARY_INV
    )
    np.testing.assert_array_equal(direct + inverse, np.full_like(gray, 255))


@pytest.mark.parametrize("shadow_strength", [20, 45])
def test_adapts_to_uneven_illumination_and_shadows(shadow_strength: int) -> None:
    scene = _illumination_scene()
    scene[10:82, 15:110] = np.clip(
        scene[10:82, 15:110].astype(int) - shadow_strength, 0, 255
    ).astype(np.uint8)
    result = adaptive_gaussian_threshold(scene, block_size=19, c=4)

    assert result.shape == scene.shape
    assert np.count_nonzero(result == 255) > 0
    assert np.count_nonzero(result == 0) > 0


def test_roi_thresholds_only_selected_region() -> None:
    gray = _illumination_scene()
    roi = (20, 18, 70, 55)
    result = adaptive_gaussian_threshold(gray, block_size=11, c=2, roi=roi)
    x, y, width, height = roi
    outside = np.ones(gray.shape, dtype=bool)
    outside[y : y + height, x : x + width] = False
    np.testing.assert_array_equal(result[outside], gray[outside])
    assert set(np.unique(result[y : y + height, x : x + width])).issubset({0, 255})


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"block_size": 2}, ValueError),
        ({"block_size": 4}, ValueError),
        ({"block_size": 3.5}, TypeError),
        ({"c": float("nan")}, ValueError),
        ({"max_value": 0}, ValueError),
        ({"max_value": 256}, ValueError),
        ({"threshold_type": cv2.THRESH_TRUNC}, ValueError),
    ],
)
def test_invalid_parameters_raise_informative_errors(
    kwargs: dict[str, object], exception: type[Exception]
) -> None:
    with pytest.raises(exception):
        AdaptiveGaussianThreshold(**kwargs)  # type: ignore[arg-type]


def test_empty_and_unsupported_images_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        adaptive_gaussian_threshold(np.empty((0, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        adaptive_gaussian_threshold(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(TypeError, match="uint8"):
        adaptive_gaussian_threshold(np.zeros((10, 10), dtype=np.float32))


def test_invalid_roi_is_rejected() -> None:
    image = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="bounds"):
        adaptive_gaussian_threshold(image, roi=(20, 20, 20, 20))
    with pytest.raises(ValueError, match="at least block_size"):
        adaptive_gaussian_threshold(image, block_size=11, roi=(0, 0, 8, 8))
