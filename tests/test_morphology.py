"""Unit tests for binary morphological operations."""

import numpy as np
import pytest

from src.segmentation.morphology import (
    MorphologyPipeline,
    apply_morphology,
    black_hat,
    closing,
    dilate,
    erode,
    gradient,
    opening,
    top_hat,
)


@pytest.fixture
def mask() -> np.ndarray:
    image = np.zeros((40, 40), dtype=np.uint8)
    image[10:30, 10:30] = 255
    image[4, 4] = 255
    image[18, 18] = 0
    return image


@pytest.mark.parametrize(
    "operation", [erode, dilate, opening, closing, gradient, top_hat, black_hat]
)
def test_operations_return_binary_without_mutating_input(mask: np.ndarray, operation) -> None:
    original = mask.copy()
    result = operation(mask)

    assert result.shape == mask.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 255})
    np.testing.assert_array_equal(mask, original)


def test_erosion_shrinks_and_dilation_expands(mask: np.ndarray) -> None:
    clean = np.zeros_like(mask)
    clean[10:30, 10:30] = 255
    assert np.count_nonzero(erode(clean)) < np.count_nonzero(clean)
    assert np.count_nonzero(dilate(clean)) > np.count_nonzero(clean)


def test_opening_removes_isolated_noise(mask: np.ndarray) -> None:
    result = opening(mask, kernel_size=3)
    assert result[4, 4] == 0
    assert np.count_nonzero(result) > 0


def test_closing_fills_small_holes(mask: np.ndarray) -> None:
    result = closing(mask, kernel_size=3)
    assert result[18, 18] == 255


def test_gradient_is_boundary_and_hat_operations_find_residuals(mask: np.ndarray) -> None:
    boundary = gradient(mask, kernel_shape="ellipse", kernel_size=3)
    white_residual = top_hat(mask, kernel_size=5)
    dark_residual = black_hat(mask, kernel_size=5)
    assert boundary[15, 15] == 0
    assert white_residual[4, 4] == 255
    assert dark_residual[18, 18] == 255


@pytest.mark.parametrize("shape", ["rectangle", "ellipse", "cross"])
@pytest.mark.parametrize("size", [3, 5, (3, 5)])
def test_supported_kernel_shapes_and_sizes(mask: np.ndarray, shape: str, size) -> None:
    result = opening(mask, kernel_shape=shape, kernel_size=size)
    assert result.shape == mask.shape


def test_iterations_change_dilation_extent(mask: np.ndarray) -> None:
    once = dilate(mask, iterations=1)
    twice = dilate(mask, iterations=2)
    assert np.count_nonzero(twice) > np.count_nonzero(once)


def test_pipeline_uses_configured_order(mask: np.ndarray) -> None:
    pipeline = MorphologyPipeline(
        opening=True,
        closing=True,
        kernel_shape="ellipse",
        kernel_size=5,
        operation_order=("closing", "opening"),
    )
    expected = opening(
        closing(mask, kernel_size=5, kernel_shape="ellipse"),
        kernel_size=5,
        kernel_shape="ellipse",
    )
    np.testing.assert_array_equal(pipeline.process(mask), expected)


def test_dispatcher_rejects_unknown_operation(mask: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        apply_morphology(mask, "skeletonize")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (np.empty((0, 4), dtype=np.uint8), ValueError),
        (np.zeros((4, 4, 3), dtype=np.uint8), ValueError),
        (np.zeros((4, 4), dtype=np.float32), TypeError),
        (np.full((4, 4), 1, dtype=np.uint8), ValueError),
    ],
)
def test_invalid_images_are_rejected(image: np.ndarray, error: type[Exception]) -> None:
    with pytest.raises(error):
        opening(image)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"kernel_size": 0}, ValueError),
        ({"kernel_size": (3, 0)}, ValueError),
        ({"kernel_size": 2.5}, TypeError),
        ({"kernel_shape": "triangle"}, ValueError),
        ({"iterations": 0}, ValueError),
        ({"iterations": 1.5}, TypeError),
    ],
)
def test_invalid_parameters_are_rejected(
    mask: np.ndarray, kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        opening(mask, **kwargs)  # type: ignore[arg-type]


def test_pipeline_rejects_invalid_order() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        MorphologyPipeline(operation_order=("opening", "opening"))  # type: ignore[arg-type]
