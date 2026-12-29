"""Binary mask cleanup operations for classical waste object localization.

This module refines threshold masks for later contour and connected-component
analysis. It does not extract features, classify objects, or alter RGB images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

BinaryImage = NDArray[np.uint8]
KernelShape = Literal["rectangle", "ellipse", "cross"]
MorphologyOperation = Literal[
    "erosion", "dilation", "opening", "closing", "gradient", "top_hat", "black_hat"
]
KernelSize = int | tuple[int, int]
_OPERATIONS: tuple[str, ...] = (
    "erosion",
    "dilation",
    "opening",
    "closing",
    "gradient",
    "top_hat",
    "black_hat",
)
_SHAPES = {
    "rectangle": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def _validate_image(image: NDArray[np.generic]) -> BinaryImage:
    """Validate the uint8 0/255 single-channel mask contract."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("image must be a 2-D single-channel binary image")
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image cannot be empty")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    if not np.all((image == 0) | (image == 255)):
        raise ValueError("image must contain only binary values 0 and 255")
    return image


def _validate_kernel(kernel_size: KernelSize, kernel_shape: KernelShape) -> tuple[int, int]:
    if isinstance(kernel_size, bool):
        raise TypeError("kernel_size must be a positive integer or a pair of integers")
    if isinstance(kernel_size, int):
        size = (kernel_size, kernel_size)
    elif isinstance(kernel_size, tuple) and len(kernel_size) == 2:
        if any(isinstance(value, bool) or not isinstance(value, int) for value in kernel_size):
            raise TypeError("kernel_size dimensions must be integers")
        size = kernel_size
    else:
        raise TypeError("kernel_size must be a positive integer or a pair of integers")
    if any(value <= 0 for value in size):
        raise ValueError("kernel_size dimensions must be positive")
    if kernel_shape not in _SHAPES:
        raise ValueError("kernel_shape must be 'rectangle', 'ellipse', or 'cross'")
    return size


def _validate_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be a positive integer")
    if iterations < 1:
        raise ValueError("iterations must be a positive integer")
    return iterations


def _kernel(kernel_size: KernelSize, kernel_shape: KernelShape) -> NDArray[np.uint8]:
    size = _validate_kernel(kernel_size, kernel_shape)
    return cv2.getStructuringElement(_SHAPES[kernel_shape], size)


def erode(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Shrink foreground regions to remove isolated pixels and salt noise.

    Args:
        image: Non-empty 2-D uint8 mask containing only 0 and 255.
        kernel_size: Positive kernel width/height or ``(width, height)``.
        kernel_shape: ``rectangle``, ``ellipse``, or ``cross``.
        iterations: Number of erosion applications; must be positive.

    Returns:
        A newly allocated binary uint8 image. The input is not modified.

    Raises:
        TypeError: If image or numeric parameters have unsupported types.
        ValueError: If image, kernel dimensions, or iterations are invalid.
    """
    source = _validate_image(image)
    count = _validate_iterations(iterations)
    return cv2.erode(source, _kernel(kernel_size, kernel_shape), iterations=count)


def dilate(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Expand foreground regions to recover size or connect close pixels."""
    source = _validate_image(image)
    count = _validate_iterations(iterations)
    return cv2.dilate(source, _kernel(kernel_size, kernel_shape), iterations=count)


def opening(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Apply erosion followed by dilation to remove small foreground noise."""
    return _apply(
        image,
        cv2.MORPH_OPEN,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


def closing(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Apply dilation followed by erosion to bridge gaps and fill small holes."""
    return _apply(
        image,
        cv2.MORPH_CLOSE,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


def gradient(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Return the dilation-minus-erosion boundary of each foreground region."""
    return _apply(
        image,
        cv2.MORPH_GRADIENT,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


def top_hat(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Extract small bright foreground regions removed by opening."""
    return _apply(
        image,
        cv2.MORPH_TOPHAT,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


def black_hat(
    image: NDArray[np.generic],
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Extract small dark holes or gaps filled by closing."""
    return _apply(
        image,
        cv2.MORPH_BLACKHAT,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


def apply_morphology(
    image: NDArray[np.generic],
    operation: MorphologyOperation = "opening",
    *,
    kernel_size: KernelSize = 3,
    kernel_shape: KernelShape = "rectangle",
    iterations: int = 1,
) -> BinaryImage:
    """Apply one named morphology operator to a binary image.

    See the individual operation functions for operator behavior. This
    dispatcher is useful when selecting an operator dynamically.
    """
    functions = {
        "erosion": erode,
        "dilation": dilate,
        "opening": opening,
        "closing": closing,
        "gradient": gradient,
        "top_hat": top_hat,
        "black_hat": black_hat,
    }
    if operation not in functions:
        raise ValueError(f"unsupported morphology operation: {operation}")
    return functions[operation](
        image,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape,
        iterations=iterations,
    )


@dataclass(frozen=True)
class MorphologyPipeline:
    """Apply selected morphological operations in a configurable order.

    Args:
        opening: Enable opening.
        closing: Enable closing.
        erosion: Enable erosion.
        dilation: Enable dilation.
        gradient: Enable morphological gradient.
        top_hat: Enable top hat extraction.
        black_hat: Enable black hat extraction.
        kernel_shape: Shared structuring element shape.
        kernel_size: Shared positive kernel size or ``(width, height)``.
        iterations: Shared positive iteration count.
        operation_order: Ordered names to execute. Disabled operations are
            skipped; enabled operations not listed here are also skipped.

    Example:
        >>> pipeline = MorphologyPipeline(
        ...     opening=True, closing=True, kernel_shape="ellipse", kernel_size=5
        ... )
        >>> cleaned = pipeline.process(binary_mask)
    """

    opening: bool = True
    closing: bool = True
    erosion: bool = False
    dilation: bool = False
    gradient: bool = False
    top_hat: bool = False
    black_hat: bool = False
    kernel_shape: KernelShape = "ellipse"
    kernel_size: KernelSize = 5
    iterations: int = 1
    operation_order: tuple[MorphologyOperation, ...] = (
        "opening",
        "closing",
        "erosion",
        "dilation",
        "gradient",
        "top_hat",
        "black_hat",
    )

    def __post_init__(self) -> None:
        for name in _OPERATIONS:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        _validate_kernel(self.kernel_size, self.kernel_shape)
        _validate_iterations(self.iterations)
        if not isinstance(self.operation_order, tuple):
            raise TypeError("operation_order must be a tuple of operation names")
        if len(set(self.operation_order)) != len(self.operation_order):
            raise ValueError("operation_order cannot contain duplicate operations")
        unknown = set(self.operation_order) - set(_OPERATIONS)
        if unknown:
            raise ValueError(f"unsupported operation in operation_order: {sorted(unknown)}")

    def process(self, image: NDArray[np.generic]) -> BinaryImage:
        """Run enabled operations in ``operation_order`` and return a new mask."""
        result = _validate_image(image)
        enabled = {name for name in _OPERATIONS if getattr(self, name)}
        for name in self.operation_order:
            if name in enabled:
                result = apply_morphology(
                    result,
                    name,  # type: ignore[arg-type]
                    kernel_size=self.kernel_size,
                    kernel_shape=self.kernel_shape,
                    iterations=self.iterations,
                )
        return result


def _apply(
    image: NDArray[np.generic],
    operation: int,
    *,
    kernel_size: KernelSize,
    kernel_shape: KernelShape,
    iterations: int,
) -> BinaryImage:
    """Shared OpenCV morphologyEx implementation."""
    source = _validate_image(image)
    count = _validate_iterations(iterations)
    return cv2.morphologyEx(
        source,
        operation,
        _kernel(kernel_size, kernel_shape),
        iterations=count,
    )
