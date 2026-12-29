"""Bounding-box extraction and visualization for detected waste contours.

Boxes retain their source contour and are suitable for a downstream crop
stage. Drawing helpers make annotations on copies; the original RGB image is
never modified. This module does not crop, segment, classify, or extract
features.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

Contour: TypeAlias = NDArray[np.int32]
RGBImage: TypeAlias = NDArray[np.uint8]
Point: TypeAlias = tuple[float, float]
RotatedCorners: TypeAlias = tuple[
    tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]
]


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned crop bounds and geometric details for one contour.

    ``area`` and ``bounding_box_area`` are ``width * height``. Rotated fields
    are ``None`` unless requested during extraction. ``contour`` associates the
    box with the geometry from which it was computed.
    """

    box_id: int
    x: int
    y: int
    width: int
    height: int
    area: int
    center: Point
    aspect_ratio: float
    contour_area: float
    bounding_box_area: int
    fill_ratio: float
    contour: Contour
    rotation_angle: float | None = None
    rotated_corners: RotatedCorners | None = None
    rotated_width: float | None = None
    rotated_height: float | None = None

    @property
    def rect(self) -> tuple[int, int, int, int]:
        """Return crop coordinates as ``(x, y, width, height)``."""
        return self.x, self.y, self.width, self.height


def _validate_rgb_image(image: NDArray[np.generic]) -> RGBImage:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have RGB shape (height, width, 3)")
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image cannot be empty")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    return image


def _validate_contour(contour: NDArray[np.generic]) -> Contour:
    if not isinstance(contour, np.ndarray):
        raise TypeError("each contour must be a NumPy array")
    if contour.ndim != 3 or contour.shape[1:] != (1, 2) or contour.shape[0] == 0:
        raise ValueError("each contour must have non-empty shape (n_points, 1, 2)")
    if contour.dtype not in (np.int32, np.int64):
        raise TypeError("contour coordinates must use an integer dtype")
    return np.ascontiguousarray(contour, dtype=np.int32)


def compute_box_statistics(
    contour: NDArray[np.generic],
    *,
    box_id: int = 0,
    include_rotated: bool = False,
) -> BoundingBox:
    """Compute axis-aligned statistics and optional rotated geometry.

    Args:
        contour: OpenCV contour array with shape ``(n_points, 1, 2)``.
        box_id: Non-negative ID to associate with the resulting box.
        include_rotated: Also calculate minimum-area rectangle, angle, and
            rounded four-corner coordinates.

    Returns:
        A :class:`BoundingBox` retaining the validated contour.

    Raises:
        TypeError: If contour or options have unsupported types.
        ValueError: If the contour is empty/invalid or box ID is negative.
    """
    if isinstance(box_id, bool) or not isinstance(box_id, int):
        raise TypeError("box_id must be a non-negative integer")
    if box_id < 0:
        raise ValueError("box_id must be a non-negative integer")
    if not isinstance(include_rotated, bool):
        raise TypeError("include_rotated must be a boolean")
    valid = _validate_contour(contour)
    x, y, width, height = cv2.boundingRect(valid)
    contour_area = float(cv2.contourArea(valid))
    box_area = width * height
    rotated_angle = rotated_width = rotated_height = None
    corners = None
    if include_rotated:
        rotated_rect = cv2.minAreaRect(valid)
        (_, _), (rotated_width, rotated_height), rotated_angle = rotated_rect
        points = np.rint(cv2.boxPoints(rotated_rect)).astype(np.int32)
        corners = tuple((int(point[0]), int(point[1])) for point in points)
    return BoundingBox(
        box_id=box_id,
        x=x,
        y=y,
        width=width,
        height=height,
        area=box_area,
        center=(x + width / 2.0, y + height / 2.0),
        aspect_ratio=(width / height) if height else float("inf"),
        contour_area=contour_area,
        bounding_box_area=box_area,
        fill_ratio=(contour_area / box_area) if box_area else 0.0,
        contour=valid,
        rotation_angle=float(rotated_angle) if rotated_angle is not None else None,
        rotated_corners=corners,
        rotated_width=float(rotated_width) if rotated_width is not None else None,
        rotated_height=float(rotated_height) if rotated_height is not None else None,
    )


def extract_bounding_boxes(
    image: NDArray[np.generic],
    contours: list[Contour] | tuple[Contour, ...],
    *,
    include_rotated: bool = False,
    min_width: int = 1,
    min_height: int = 1,
    min_area: int = 1,
    max_area: int | None = None,
    aspect_ratio_range: tuple[float, float] | None = None,
) -> list[BoundingBox]:
    """Extract validated boxes for contours within an original RGB image.

    Invalid contour coordinates outside the RGB image bounds are rejected.
    Filtering is applied before IDs are assigned, so accepted boxes have
    contiguous IDs starting from zero.

    Args:
        image: Original non-empty uint8 RGB image; it is never modified.
        contours: Filtered OpenCV contours from contour detection.
        include_rotated: Include minimum-area rotated rectangle details.
        min_width: Smallest accepted axis-aligned width in pixels.
        min_height: Smallest accepted axis-aligned height in pixels.
        min_area: Smallest accepted axis-aligned area in square pixels.
        max_area: Optional largest accepted axis-aligned area.
        aspect_ratio_range: Optional inclusive ``(min, max)`` width/height.

    Returns:
        Accepted :class:`BoundingBox` objects in contour input order.

    Raises:
        TypeError: If image, contours, or numeric options have invalid types.
        ValueError: If dimensions, bounds, or filter ranges are invalid.
    """
    rgb = _validate_rgb_image(image)
    _validate_contour_collection(contours)
    _validate_filters(min_width, min_height, min_area, max_area, aspect_ratio_range)
    candidates: list[BoundingBox] = []
    image_height, image_width = rgb.shape[:2]
    for contour in contours:
        valid = _validate_contour(contour)
        points = valid.reshape(-1, 2)
        if (
            np.any(points[:, 0] < 0)
            or np.any(points[:, 1] < 0)
            or np.any(points[:, 0] >= image_width)
            or np.any(points[:, 1] >= image_height)
        ):
            raise ValueError("contour coordinates must fall within the RGB image bounds")
        box = compute_box_statistics(valid, include_rotated=include_rotated)
        if _box_passes_filters(
            box,
            min_width=min_width,
            min_height=min_height,
            min_area=min_area,
            max_area=max_area,
            aspect_ratio_range=aspect_ratio_range,
        ):
            candidates.append(box)
    return [replace(box, box_id=box_id) for box_id, box in enumerate(candidates)]


def filter_bounding_boxes(
    boxes: list[BoundingBox] | tuple[BoundingBox, ...],
    *,
    min_width: int = 1,
    min_height: int = 1,
    min_area: int = 1,
    max_area: int | None = None,
    aspect_ratio_range: tuple[float, float] | None = None,
) -> list[BoundingBox]:
    """Filter previously extracted boxes while preserving their IDs."""
    if not isinstance(boxes, (list, tuple)):
        raise TypeError("boxes must be a list or tuple of BoundingBox objects")
    _validate_filters(min_width, min_height, min_area, max_area, aspect_ratio_range)
    if any(not isinstance(box, BoundingBox) for box in boxes):
        raise TypeError("boxes must contain only BoundingBox objects")
    return [
        box
        for box in boxes
        if _box_passes_filters(
            box,
            min_width=min_width,
            min_height=min_height,
            min_area=min_area,
            max_area=max_area,
            aspect_ratio_range=aspect_ratio_range,
        )
    ]


def _validate_contour_collection(contours: object) -> None:
    if not isinstance(contours, (list, tuple)):
        raise TypeError("contours must be a list or tuple of OpenCV contours")


def _validate_filters(
    min_width: int,
    min_height: int,
    min_area: int,
    max_area: int | None,
    aspect_ratio_range: tuple[float, float] | None,
) -> None:
    for name, value in (
        ("min_width", min_width),
        ("min_height", min_height),
        ("min_area", min_area),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if max_area is not None:
        if isinstance(max_area, bool) or not isinstance(max_area, int):
            raise TypeError("max_area must be a non-negative integer or None")
        if max_area < min_area:
            raise ValueError("max_area must be greater than or equal to min_area")
    if aspect_ratio_range is not None:
        if not isinstance(aspect_ratio_range, tuple) or len(aspect_ratio_range) != 2:
            raise TypeError("aspect_ratio_range must be a two-value tuple")
        low, high = aspect_ratio_range
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in aspect_ratio_range
        ):
            raise TypeError("aspect_ratio_range values must be numbers")
        if not np.isfinite(low) or not np.isfinite(high) or low < 0 or low > high:
            raise ValueError("aspect_ratio_range must contain finite ordered non-negative bounds")


def _box_passes_filters(
    box: BoundingBox,
    *,
    min_width: int,
    min_height: int,
    min_area: int,
    max_area: int | None,
    aspect_ratio_range: tuple[float, float] | None,
) -> bool:
    if box.width < min_width or box.height < min_height or box.area < min_area:
        return False
    if max_area is not None and box.area > max_area:
        return False
    return aspect_ratio_range is None or (
        aspect_ratio_range[0] <= box.aspect_ratio <= aspect_ratio_range[1]
    )


def draw_bounding_boxes(
    image: NDArray[np.generic],
    boxes: list[BoundingBox] | tuple[BoundingBox, ...],
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_ids: bool = True,
    show_dimensions: bool = True,
    show_centers: bool = True,
) -> RGBImage:
    """Draw axis-aligned boxes and optional IDs, dimensions, and centers.

    Args:
        image: Original uint8 RGB image.
        boxes: Bounding boxes to render.
        color: RGB drawing color.
        thickness: Positive line thickness in pixels.
        show_ids: Draw each stable box ID.
        show_dimensions: Draw ``width x height`` text.
        show_centers: Draw a marker at each box center.

    Returns:
        An annotated copy of the input image.
    """
    output = _prepare_drawing(image, boxes, color, thickness)
    if not isinstance(show_ids, bool):
        raise TypeError("show_ids must be a boolean")
    if not isinstance(show_dimensions, bool):
        raise TypeError("show_dimensions must be a boolean")
    if not isinstance(show_centers, bool):
        raise TypeError("show_centers must be a boolean")
    for box in boxes:
        cv2.rectangle(
            output,
            (box.x, box.y),
            (box.x + box.width - 1, box.y + box.height - 1),
            color,
            thickness,
        )
        if show_ids or show_dimensions:
            label_parts = []
            if show_ids:
                label_parts.append(str(box.box_id))
            if show_dimensions:
                label_parts.append(f"{box.width}x{box.height}")
            cv2.putText(
                output,
                " ".join(label_parts),
                (box.x, max(0, box.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness,
                cv2.LINE_AA,
            )
        if show_centers:
            center = (int(round(box.center[0])), int(round(box.center[1])))
            cv2.circle(output, center, max(2, thickness + 1), color, -1)
    return output


def draw_rotated_boxes(
    image: NDArray[np.generic],
    boxes: list[BoundingBox] | tuple[BoundingBox, ...],
    *,
    color: tuple[int, int, int] = (255, 128, 0),
    thickness: int = 2,
    show_ids: bool = True,
) -> RGBImage:
    """Draw optional rotated rectangle geometry on a copied RGB image.

    Boxes without rotated geometry are skipped.
    """
    output = _prepare_drawing(image, boxes, color, thickness)
    if not isinstance(show_ids, bool):
        raise TypeError("show_ids must be a boolean")
    for box in boxes:
        if box.rotated_corners is None:
            continue
        points = np.asarray(box.rotated_corners, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [points], True, color, thickness)
        if show_ids:
            center = (int(round(box.center[0])), int(round(box.center[1])))
            cv2.putText(
                output,
                str(box.box_id),
                center,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return output


def _prepare_drawing(
    image: NDArray[np.generic],
    boxes: list[BoundingBox] | tuple[BoundingBox, ...],
    color: tuple[int, int, int],
    thickness: int,
) -> RGBImage:
    output = _validate_rgb_image(image).copy()
    if not isinstance(boxes, (list, tuple)):
        raise TypeError("boxes must be a list or tuple")
    if any(not isinstance(box, BoundingBox) for box in boxes):
        raise TypeError("boxes must contain only BoundingBox objects")
    if not isinstance(color, tuple) or len(color) != 3:
        raise TypeError("color must be an RGB integer tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in color):
        raise TypeError("color values must be integers")
    if any(value < 0 or value > 255 for value in color):
        raise ValueError("color values must be between 0 and 255")
    if isinstance(thickness, bool) or not isinstance(thickness, int):
        raise TypeError("thickness must be a positive integer")
    if thickness < 1:
        raise ValueError("thickness must be a positive integer")
    return output
