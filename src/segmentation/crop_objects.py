"""Crop detected waste objects from the original RGB image.

Cropping uses validated axis-aligned :class:`~src.segmentation.bounding_boxes.BoundingBox`
coordinates and preserves source pixel values and color. Binary localization
masks are never accepted as crop input. Crops are ready for feature extraction
or a deep-learning classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from .bounding_boxes import BoundingBox

RGBImage: TypeAlias = NDArray[np.uint8]


@dataclass(frozen=True)
class CropMetadata:
    """Coordinates and dimensions describing one extracted object crop.

    Original box coordinates and the actual crop rectangle are both retained;
    they differ when padding is requested. Image dimensions are stored as
    separate width and height values in pixels.
    """

    object_id: int
    bbox_x: int
    bbox_y: int
    bbox_width: int
    bbox_height: int
    crop_x: int
    crop_y: int
    crop_width: int
    crop_height: int
    original_image_width: int
    original_image_height: int
    crop_center: tuple[float, float]
    bounding_box_area: int
    filename: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True)
class CroppedObject:
    """An RGB crop paired with its reusable metadata."""

    image: RGBImage
    metadata: CropMetadata


def generate_crop_metadata(
    box: BoundingBox,
    *,
    image_shape: tuple[int, int],
    crop_rect: tuple[int, int, int, int] | None = None,
    filename: str | None = None,
    include_timestamp: bool = False,
) -> CropMetadata:
    """Build metadata for one crop from a validated box and crop rectangle.

    Args:
        box: Source validated bounding box.
        image_shape: Original image shape as ``(height, width)``.
        crop_rect: Actual crop rectangle ``(x, y, width, height)``. Defaults
            to the source box rectangle.
        filename: Optional saved crop filename.
        include_timestamp: Include a UTC ISO 8601 creation timestamp.

    Returns:
        Metadata containing source box and actual crop geometry.

    Raises:
        TypeError: If inputs have unsupported types.
        ValueError: If image dimensions or crop rectangle are invalid.
    """
    if not isinstance(box, BoundingBox):
        raise TypeError("box must be a BoundingBox")
    height, width = _validate_image_shape(image_shape)
    _validate_box_bounds(box, width, height)
    if crop_rect is None:
        crop_rect = box.rect
    x, y, crop_width, crop_height = _validate_rect(crop_rect, width, height)
    if filename is not None and not isinstance(filename, str):
        raise TypeError("filename must be a string or None")
    if not isinstance(include_timestamp, bool):
        raise TypeError("include_timestamp must be a boolean")
    timestamp = datetime.now(timezone.utc).isoformat() if include_timestamp else None
    return CropMetadata(
        object_id=box.box_id,
        bbox_x=box.x,
        bbox_y=box.y,
        bbox_width=box.width,
        bbox_height=box.height,
        crop_x=x,
        crop_y=y,
        crop_width=crop_width,
        crop_height=crop_height,
        original_image_width=width,
        original_image_height=height,
        crop_center=(x + crop_width / 2.0, y + crop_height / 2.0),
        bounding_box_area=box.width * box.height,
        filename=filename,
        timestamp=timestamp,
    )


def crop_single_object(
    image: NDArray[np.generic],
    box: BoundingBox,
    *,
    padding_enabled: bool = False,
    padding_size: int = 0,
    auto_clip: bool = True,
    include_timestamp: bool = False,
) -> CroppedObject:
    """Extract one object as an independent RGB array.

    Padding expands the axis-aligned bounding rectangle. If ``auto_clip`` is
    true, expansion is clipped at image edges; otherwise a padded crop that
    crosses an edge raises ``ValueError``. The source box itself must always
    lie fully within the image.

    Args:
        image: Original non-empty uint8 RGB image.
        box: Validated bounding box produced from this image.
        padding_enabled: Whether to add padding around the box.
        padding_size: Padding on each side in pixels, non-negative.
        auto_clip: Clip padded coordinates to image boundaries.
        include_timestamp: Add a UTC timestamp to crop metadata.

    Returns:
        A :class:`CroppedObject` containing a copied RGB crop and metadata.

    Raises:
        TypeError: If image, box, or option types are invalid.
        ValueError: If the image, box, padding, or resulting crop is invalid.
    """
    rgb = _validate_rgb_image(image)
    if not isinstance(box, BoundingBox):
        raise TypeError("box must be a BoundingBox")
    _validate_padding(padding_enabled, padding_size, auto_clip)
    image_height, image_width = rgb.shape[:2]
    _validate_box_bounds(box, image_width, image_height)

    padding = padding_size if padding_enabled else 0
    x1 = box.x - padding
    y1 = box.y - padding
    x2 = box.x + box.width + padding
    y2 = box.y + box.height + padding
    if auto_clip:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image_width, x2)
        y2 = min(image_height, y2)
    elif x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
        raise ValueError("padded crop would exceed image bounds while auto_clip is disabled")
    crop_rect = (x1, y1, x2 - x1, y2 - y1)
    _validate_rect(crop_rect, image_width, image_height)
    cropped = rgb[y1:y2, x1:x2].copy()
    metadata = generate_crop_metadata(
        box,
        image_shape=(image_height, image_width),
        crop_rect=crop_rect,
        include_timestamp=include_timestamp,
    )
    return CroppedObject(image=cropped, metadata=metadata)


def crop_objects(
    image: NDArray[np.generic],
    boxes: list[BoundingBox] | tuple[BoundingBox, ...],
    *,
    padding_enabled: bool = False,
    padding_size: int = 0,
    auto_clip: bool = True,
    include_timestamp: bool = False,
    output_dir: str | Path | None = None,
    filename_template: str = "object_{object_number:04d}.{extension}",
    image_format: str = "png",
    jpeg_quality: int = 95,
    png_compression: int = 3,
) -> list[CroppedObject]:
    """Crop every box from the original RGB image, optionally saving results.

    If ``output_dir`` is supplied, it is created as needed and crops are saved
    there. The default filename numbers objects from 1 while metadata retains
    the zero-based box ID. PNG is lossless and recommended when preserving all
    pixel values is required.

    Args:
        image: Original non-empty uint8 RGB image, never modified.
        boxes: Validated bounding boxes from the bounding-box stage.
        padding_enabled: Expand each box by ``padding_size`` pixels per side.
        padding_size: Non-negative padding width.
        auto_clip: Clip padded crops at image boundaries.
        include_timestamp: Include UTC creation times in metadata.
        output_dir: Optional destination directory for saving crop files.
        filename_template: Format string with ``object_id``, ``object_number``,
            and ``extension`` fields.
        image_format: ``png`` or ``jpeg`` (``jpg`` is also accepted).
        jpeg_quality: JPEG quality from 0 through 100.
        png_compression: PNG compression level from 0 through 9.

    Returns:
        Cropped RGB arrays paired with metadata, in input box order.

    Raises:
        TypeError: If the image, boxes, or parameters have unsupported types.
        ValueError: If boxes, padding, format, encoding settings, or filename
            template are invalid.
        OSError: If a crop cannot be written to the requested output directory.
    """
    rgb = _validate_rgb_image(image)
    _validate_box_collection(boxes)
    _validate_padding(padding_enabled, padding_size, auto_clip)
    normalized_format = _normalize_format(image_format)
    _validate_encoding(jpeg_quality, png_compression)
    if not isinstance(include_timestamp, bool):
        raise TypeError("include_timestamp must be a boolean")

    crops = [
        crop_single_object(
            rgb,
            box,
            padding_enabled=padding_enabled,
            padding_size=padding_size,
            auto_clip=auto_clip,
            include_timestamp=include_timestamp,
        )
        for box in boxes
    ]
    if output_dir is not None:
        crops = save_crops(
            crops,
            output_dir,
            filename_template=filename_template,
            image_format=normalized_format,
            jpeg_quality=jpeg_quality,
            png_compression=png_compression,
        )
    return crops


def save_crops(
    crops: list[CroppedObject] | tuple[CroppedObject, ...],
    output_dir: str | Path,
    *,
    filename_template: str = "object_{object_number:04d}.{extension}",
    image_format: str = "png",
    jpeg_quality: int = 95,
    png_compression: int = 3,
) -> list[CroppedObject]:
    """Save crop images and return copies of results with filenames recorded.

    Args:
        crops: Crops to save.
        output_dir: Destination directory, created when absent.
        filename_template: Name template with ``object_id``,
            ``object_number`` (one-based), and ``extension`` fields.
        image_format: PNG, JPEG, or JPG.
        jpeg_quality: JPEG quality from 0 through 100.
        png_compression: PNG compression from 0 through 9.

    Returns:
        New crop records whose metadata includes each saved filename.

    Raises:
        TypeError: If arguments have unsupported types.
        ValueError: If encoding or filename settings are invalid.
        OSError: If the directory cannot be created or a file cannot be saved.
    """
    _validate_crop_collection(crops)
    destination = Path(output_dir)
    normalized_format = _normalize_format(image_format)
    _validate_encoding(jpeg_quality, png_compression)
    if not isinstance(filename_template, str) or not filename_template:
        raise ValueError("filename_template must be a non-empty string")
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        raise OSError(f"output path is not a directory: {destination}")

    saved: list[CroppedObject] = []
    extension = "jpg" if normalized_format == "jpeg" else "png"
    for crop in crops:
        object_number = crop.metadata.object_id + 1
        try:
            filename = filename_template.format(
                object_id=crop.metadata.object_id,
                object_number=object_number,
                extension=extension,
            )
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError("filename_template contains an invalid format field") from exc
        if Path(filename).name != filename or filename in (".", ".."):
            raise ValueError("filename_template must produce a filename without directories")
        path = destination / filename
        if normalized_format == "jpeg":
            encoded_image = cv2.cvtColor(crop.image, cv2.COLOR_RGB2BGR)
            parameters = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        else:
            encoded_image = cv2.cvtColor(crop.image, cv2.COLOR_RGB2BGR)
            parameters = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
        if not cv2.imwrite(str(path), encoded_image, parameters):
            raise OSError(f"could not save crop image: {path}")
        saved.append(
            replace(crop, metadata=replace(crop.metadata, filename=filename))
        )
    return saved


def draw_crop_regions(
    image: NDArray[np.generic],
    crops: list[CroppedObject] | tuple[CroppedObject, ...],
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_ids: bool = True,
) -> RGBImage:
    """Draw actual crop rectangles and optional object IDs on an RGB copy."""
    output = _validate_rgb_image(image).copy()
    _validate_crop_collection(crops)
    _validate_draw_options(color, thickness)
    if not isinstance(show_ids, bool):
        raise TypeError("show_ids must be a boolean")
    image_height, image_width = output.shape[:2]
    for crop in crops:
        meta = crop.metadata
        x, y, width, height = _validate_rect(
            (meta.crop_x, meta.crop_y, meta.crop_width, meta.crop_height),
            image_width,
            image_height,
        )
        cv2.rectangle(output, (x, y), (x + width - 1, y + height - 1), color, thickness)
        if show_ids:
            cv2.putText(
                output,
                str(meta.object_id),
                (x, max(0, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return output


def create_contact_sheet(
    crops: list[CroppedObject] | tuple[CroppedObject, ...],
    *,
    columns: int = 3,
    padding: int = 8,
    background: tuple[int, int, int] = (24, 24, 24),
    include_labels: bool = True,
) -> RGBImage:
    """Arrange crops in a labeled RGB grid without resizing crop pixels.

    Cells use the largest crop dimensions. Smaller crops are centered in their
    cells, so the sheet is useful for visual comparison while each source crop
    remains unchanged.
    """
    _validate_crop_collection(crops)
    if isinstance(columns, bool) or not isinstance(columns, int):
        raise TypeError("columns must be a positive integer")
    if columns < 1:
        raise ValueError("columns must be a positive integer")
    if isinstance(padding, bool) or not isinstance(padding, int):
        raise TypeError("padding must be a non-negative integer")
    if padding < 0:
        raise ValueError("padding must be a non-negative integer")
    _validate_color(background)
    if not isinstance(include_labels, bool):
        raise TypeError("include_labels must be a boolean")
    if not crops:
        return np.full((1, 1, 3), background, dtype=np.uint8)

    cell_height = max(crop.image.shape[0] for crop in crops)
    cell_width = max(crop.image.shape[1] for crop in crops)
    rows = (len(crops) + columns - 1) // columns
    sheet = np.full(
        (
            rows * cell_height + (rows + 1) * padding,
            columns * cell_width + (columns + 1) * padding,
            3,
        ),
        background,
        dtype=np.uint8,
    )
    for index, crop in enumerate(crops):
        row, column = divmod(index, columns)
        y = padding + row * (cell_height + padding)
        x = padding + column * (cell_width + padding)
        crop_height, crop_width = crop.image.shape[:2]
        y += (cell_height - crop_height) // 2
        x += (cell_width - crop_width) // 2
        sheet[y : y + crop_height, x : x + crop_width] = crop.image
        if include_labels:
            cv2.putText(
                sheet,
                f"Object {crop.metadata.object_id}",
                (padding + column * (cell_width + padding),
                 padding + row * (cell_height + padding) + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return sheet


def _validate_rgb_image(image: NDArray[np.generic]) -> RGBImage:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array containing the original RGB image")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have RGB shape (height, width, 3)")
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image cannot be empty")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    return image


def _validate_box_bounds(box: BoundingBox, image_width: int, image_height: int) -> None:
    if isinstance(box.box_id, bool) or not isinstance(box.box_id, int) or box.box_id < 0:
        raise ValueError("box ID must be a non-negative integer")
    for name, value in (("x", box.x), ("y", box.y), ("width", box.width), ("height", box.height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"bounding box {name} must be an integer")
    if box.x < 0 or box.y < 0 or box.width <= 0 or box.height <= 0:
        raise ValueError("bounding box coordinates must be non-negative with positive dimensions")
    if box.x + box.width > image_width or box.y + box.height > image_height:
        raise ValueError("bounding box must lie fully within the image bounds")


def _validate_box_collection(boxes: object) -> None:
    if not isinstance(boxes, (list, tuple)):
        raise TypeError("boxes must be a list or tuple of BoundingBox objects")
    if any(not isinstance(box, BoundingBox) for box in boxes):
        raise TypeError("boxes must contain only BoundingBox objects")


def _validate_padding(enabled: bool, size: int, auto_clip: bool) -> None:
    if not isinstance(enabled, bool):
        raise TypeError("padding_enabled must be a boolean")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("padding_size must be a non-negative integer")
    if size < 0:
        raise ValueError("padding_size must be a non-negative integer")
    if not isinstance(auto_clip, bool):
        raise TypeError("auto_clip must be a boolean")


def _validate_image_shape(shape: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise TypeError("image_shape must be a (height, width) tuple")
    height, width = shape
    if any(isinstance(value, bool) or not isinstance(value, int) for value in shape):
        raise TypeError("image_shape dimensions must be integers")
    if height <= 0 or width <= 0:
        raise ValueError("image_shape dimensions must be positive")
    return height, width


def _validate_rect(
    rect: tuple[int, int, int, int], image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    if not isinstance(rect, tuple) or len(rect) != 4:
        raise TypeError("crop rectangle must be an (x, y, width, height) tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in rect):
        raise TypeError("crop rectangle values must be integers")
    x, y, width, height = rect
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("crop rectangle must have non-negative coordinates and positive size")
    if x + width > image_width or y + height > image_height:
        raise ValueError("crop rectangle must lie fully within image bounds")
    return rect


def _normalize_format(image_format: str) -> str:
    if not isinstance(image_format, str):
        raise TypeError("image_format must be 'png' or 'jpeg'")
    normalized = image_format.lower()
    if normalized == "jpg":
        normalized = "jpeg"
    if normalized not in ("png", "jpeg"):
        raise ValueError("image_format must be 'png' or 'jpeg'")
    return normalized


def _validate_encoding(jpeg_quality: int, png_compression: int) -> None:
    if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int):
        raise TypeError("jpeg_quality must be an integer from 0 through 100")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be from 0 through 100")
    if isinstance(png_compression, bool) or not isinstance(png_compression, int):
        raise TypeError("png_compression must be an integer from 0 through 9")
    if not 0 <= png_compression <= 9:
        raise ValueError("png_compression must be from 0 through 9")


def _validate_crop_collection(crops: object) -> None:
    if not isinstance(crops, (list, tuple)):
        raise TypeError("crops must be a list or tuple of CroppedObject values")
    for crop in crops:
        if not isinstance(crop, CroppedObject):
            raise TypeError("crops must contain only CroppedObject values")
        _validate_rgb_image(crop.image)
        if not isinstance(crop.metadata, CropMetadata):
            raise TypeError("each crop must contain CropMetadata")
        if crop.image.shape[:2] != (crop.metadata.crop_height, crop.metadata.crop_width):
            raise ValueError("crop image dimensions must match its metadata")


def _validate_draw_options(color: tuple[int, int, int], thickness: int) -> None:
    _validate_color(color)
    if isinstance(thickness, bool) or not isinstance(thickness, int):
        raise TypeError("thickness must be a positive integer")
    if thickness < 1:
        raise ValueError("thickness must be a positive integer")


def _validate_color(color: tuple[int, int, int]) -> None:
    if not isinstance(color, tuple) or len(color) != 3:
        raise TypeError("color must be an RGB integer tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in color):
        raise TypeError("color values must be integers")
    if any(value < 0 or value > 255 for value in color):
        raise ValueError("color values must be between 0 and 255")
