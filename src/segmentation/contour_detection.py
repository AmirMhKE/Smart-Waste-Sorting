"""Contour detection, filtering, statistics, and visualization utilities.

Contours produced here describe object boundaries in a cleaned binary mask.
They are intended for bounding-box extraction and cropping from a separately
preserved RGB image; this module does not classify or characterize objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

Contour = NDArray[np.int32]
ContourMode = Literal[
    cv2.RETR_EXTERNAL, cv2.RETR_LIST, cv2.RETR_TREE, cv2.RETR_CCOMP
]
ApproximationMethod = Literal[
    cv2.CHAIN_APPROX_SIMPLE,
    cv2.CHAIN_APPROX_NONE,
    cv2.CHAIN_APPROX_TC89_L1,
    cv2.CHAIN_APPROX_TC89_KCOS,
]
_RETRIEVAL_MODES = {
    cv2.RETR_EXTERNAL,
    cv2.RETR_LIST,
    cv2.RETR_TREE,
    cv2.RETR_CCOMP,
}
_APPROXIMATION_METHODS = {
    cv2.CHAIN_APPROX_SIMPLE,
    cv2.CHAIN_APPROX_NONE,
    cv2.CHAIN_APPROX_TC89_L1,
    cv2.CHAIN_APPROX_TC89_KCOS,
}


@dataclass(frozen=True)
class ContourStatistics:
    """Geometric measurements associated with one OpenCV contour.

    ``bounding_rect`` is ``(x, y, width, height)``. The rotated rectangle is
    OpenCV's ``((center_x, center_y), (width, height), angle)`` tuple. A
    degenerate contour has ``centroid=None`` and zero solidity when its hull
    area is zero.
    """

    contour: Contour
    area: float
    perimeter: float
    bounding_rect: tuple[int, int, int, int]
    rotated_bounding_rect: tuple[tuple[float, float], tuple[float, float], float]
    centroid: tuple[float, float] | None
    convex_hull: Contour
    aspect_ratio: float
    extent: float
    solidity: float


@dataclass(frozen=True)
class ContourDetectionConfig:
    """OpenCV contour extraction settings.

    Args:
        retrieval_mode: One of ``RETR_EXTERNAL``, ``RETR_LIST``, ``RETR_TREE``,
            or ``RETR_CCOMP``.
        approximation_method: One of the supported OpenCV chain methods.
    """

    retrieval_mode: ContourMode = cv2.RETR_EXTERNAL
    approximation_method: ApproximationMethod = cv2.CHAIN_APPROX_SIMPLE

    def __post_init__(self) -> None:
        if (
            isinstance(self.retrieval_mode, bool)
            or not isinstance(self.retrieval_mode, int)
            or self.retrieval_mode not in _RETRIEVAL_MODES
        ):
            raise ValueError("unsupported contour retrieval mode")
        if (
            isinstance(self.approximation_method, bool)
            or not isinstance(self.approximation_method, int)
            or self.approximation_method not in _APPROXIMATION_METHODS
        ):
            raise ValueError("unsupported contour approximation method")


def _validate_binary_image(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    """Validate non-empty 2-D uint8 input containing only 0 and 255."""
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


def _validate_contour(contour: NDArray[np.generic]) -> Contour:
    if not isinstance(contour, np.ndarray):
        raise TypeError("contour must be a NumPy array")
    if contour.ndim != 3 or contour.shape[1:] != (1, 2) or contour.shape[0] == 0:
        raise ValueError("contour must have non-empty shape (n_points, 1, 2)")
    if contour.dtype not in (np.int32, np.int64):
        raise TypeError("contour coordinates must use an integer dtype")
    return np.ascontiguousarray(contour, dtype=np.int32)


def detect_contours(
    image: NDArray[np.generic],
    *,
    retrieval_mode: ContourMode = cv2.RETR_EXTERNAL,
    approximation_method: ApproximationMethod = cv2.CHAIN_APPROX_SIMPLE,
) -> list[Contour]:
    """Detect contours in a cleaned binary mask.

    Args:
        image: Non-empty 2-D uint8 mask containing only 0 and 255.
        retrieval_mode: OpenCV external, list, tree, or two-level CCOMP mode.
        approximation_method: OpenCV SIMPLE, NONE, TC89_L1, or TC89_KCOS.

    Returns:
        Contours as OpenCV ``(n_points, 1, 2)`` int32 arrays. This function
        returns all contours found; use :func:`filter_contours` to reject noise.

    Raises:
        TypeError: If the image or mode arguments have unsupported types.
        ValueError: If the image or contour modes are invalid.
    """
    source = _validate_binary_image(image)
    config = ContourDetectionConfig(retrieval_mode, approximation_method)
    contours, _ = cv2.findContours(
        source,
        config.retrieval_mode,
        config.approximation_method,
    )
    return contours


def compute_contour_statistics(contour: NDArray[np.generic]) -> ContourStatistics:
    """Compute reusable geometric statistics for a single contour.

    Args:
        contour: OpenCV contour array with shape ``(n_points, 1, 2)``.

    Returns:
        Area, perimeter, axis-aligned and rotated boxes, centroid, convex hull,
        aspect ratio, extent, and solidity.

    Raises:
        TypeError: If contour coordinates are not an integer NumPy array.
        ValueError: If contour is empty or has an incompatible shape.
    """
    valid = _validate_contour(contour)
    area = float(cv2.contourArea(valid))
    perimeter = float(cv2.arcLength(valid, True))
    x, y, width, height = cv2.boundingRect(valid)
    rect = cv2.minAreaRect(valid)
    moments = cv2.moments(valid)
    centroid = None
    if moments["m00"] != 0:
        centroid = (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
    hull = cv2.convexHull(valid)
    hull_area = float(cv2.contourArea(hull))
    box_area = width * height
    return ContourStatistics(
        contour=valid,
        area=area,
        perimeter=perimeter,
        bounding_rect=(x, y, width, height),
        rotated_bounding_rect=rect,
        centroid=centroid,
        convex_hull=hull,
        aspect_ratio=(width / height) if height else float("inf"),
        extent=(area / box_area) if box_area else 0.0,
        solidity=(area / hull_area) if hull_area else 0.0,
    )


def filter_contours(
    contours: list[Contour] | tuple[Contour, ...],
    *,
    min_area: float = 0.0,
    max_area: float | None = None,
    min_width: int = 0,
    min_height: int = 0,
    aspect_ratio_range: tuple[float, float] | None = None,
    solidity_range: tuple[float, float] | None = None,
) -> list[Contour]:
    """Filter contours by area, bounding size, aspect ratio, and solidity.

    Bounds are inclusive. ``aspect_ratio_range`` is based on width / height.
    Solidity is contour area divided by convex-hull area. Set any maximum to
    ``None`` or omit optional range filters to disable that criterion.
    """
    if not isinstance(contours, (list, tuple)):
        raise TypeError("contours must be a list or tuple of OpenCV contours")
    if isinstance(min_area, bool) or not isinstance(min_area, (int, float)):
        raise TypeError("min_area must be a finite non-negative number")
    if not np.isfinite(min_area) or min_area < 0:
        raise ValueError("min_area must be a finite non-negative number")
    if max_area is not None:
        if isinstance(max_area, bool) or not isinstance(max_area, (int, float)):
            raise TypeError("max_area must be a finite number or None")
        if not np.isfinite(max_area) or max_area < min_area:
            raise ValueError("max_area must be finite and greater than or equal to min_area")
    for name, value in (("min_width", min_width), ("min_height", min_height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    _validate_range("aspect_ratio_range", aspect_ratio_range, lower_bound=0.0)
    _validate_range("solidity_range", solidity_range, lower_bound=0.0, upper_bound=1.0)

    accepted: list[Contour] = []
    for contour in contours:
        stats = compute_contour_statistics(contour)
        if stats.area < min_area or (max_area is not None and stats.area > max_area):
            continue
        _, _, width, height = stats.bounding_rect
        if width < min_width or height < min_height:
            continue
        if aspect_ratio_range is not None and not (
            aspect_ratio_range[0] <= stats.aspect_ratio <= aspect_ratio_range[1]
        ):
            continue
        if solidity_range is not None and not (
            solidity_range[0] <= stats.solidity <= solidity_range[1]
        ):
            continue
        accepted.append(stats.contour)
    return accepted


def _validate_range(
    name: str,
    value: tuple[float, float] | None,
    *,
    lower_bound: float,
    upper_bound: float | None = None,
) -> None:
    if value is None:
        return
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be a two-value tuple")
    low, high = value
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise TypeError(f"{name} values must be numbers")
    if not np.isfinite(low) or not np.isfinite(high) or low < lower_bound or low > high:
        raise ValueError(f"{name} must contain finite ordered bounds")
    if upper_bound is not None and high > upper_bound:
        raise ValueError(f"{name} upper bound must be at most {upper_bound}")


def draw_contours(
    image: NDArray[np.generic],
    contours: list[Contour] | tuple[Contour, ...],
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> NDArray[np.uint8]:
    """Draw contour outlines on a copied grayscale, RGB, or RGBA image.

    Color values follow the input's channel order (RGB/RGBA for color images).
    A 2-D image is converted to RGB before drawing.
    """
    output = _validate_visual_image(image)
    valid_contours = _validate_contours(contours)
    _validate_color(color)
    _validate_thickness(thickness)
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(output, valid_contours, -1, color, thickness)
    return output


def draw_contour_labels(
    image: NDArray[np.generic],
    contours: list[Contour] | tuple[Contour, ...],
    *,
    color: tuple[int, int, int] = (255, 0, 0),
    thickness: int = 2,
    font_scale: float = 0.5,
    show_centroids: bool = True,
) -> NDArray[np.uint8]:
    """Draw contour outlines, numeric IDs, and optional centroid markers."""
    output = _validate_visual_image(image)
    valid_contours = _validate_contours(contours)
    _validate_color(color)
    _validate_thickness(thickness)
    if isinstance(font_scale, bool) or not isinstance(font_scale, (int, float)):
        raise TypeError("font_scale must be a positive finite number")
    if not np.isfinite(font_scale) or font_scale <= 0:
        raise ValueError("font_scale must be a positive finite number")
    if not isinstance(show_centroids, bool):
        raise TypeError("show_centroids must be a boolean")
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(output, valid_contours, -1, color, thickness)
    for index, contour in enumerate(valid_contours):
        stats = compute_contour_statistics(contour)
        x, y, _, _ = stats.bounding_rect
        cv2.putText(
            output,
            str(index),
            (x, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(font_scale),
            color,
            thickness,
            cv2.LINE_AA,
        )
        if show_centroids and stats.centroid is not None:
            center = tuple(int(round(value)) for value in stats.centroid)
            cv2.circle(output, center, max(2, thickness + 1), color, -1)
    return output


def _validate_visual_image(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("image must be a non-empty grayscale or color image")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("color image must have 3 or 4 channels")
    return image.copy()


def _validate_contours(
    contours: list[Contour] | tuple[Contour, ...],
) -> list[Contour]:
    if not isinstance(contours, (list, tuple)):
        raise TypeError("contours must be a list or tuple")
    return [_validate_contour(contour) for contour in contours]


def _validate_color(color: tuple[int, int, int]) -> None:
    if not isinstance(color, tuple) or len(color) != 3:
        raise TypeError("color must be a 3-integer tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in color):
        raise TypeError("color values must be integers")
    if any(value < 0 or value > 255 for value in color):
        raise ValueError("color values must be between 0 and 255")


def _validate_thickness(thickness: int) -> None:
    if isinstance(thickness, bool) or not isinstance(thickness, int):
        raise TypeError("thickness must be a positive integer")
    if thickness < 1:
        raise ValueError("thickness must be a positive integer")
