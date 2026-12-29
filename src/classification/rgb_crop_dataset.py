"""Validate, organize, and optionally standardize original RGB object crops.

This package bridges classical localization and downstream feature/model
stages. It performs no thresholding, enhancement, feature extraction, or
classification. Input crops retain their RGB pixels unless explicit resizing
is requested.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.segmentation.crop_objects import CroppedObject

RGBImage: TypeAlias = NDArray[np.uint8]
_LOGGER = logging.getLogger(__name__)
_INTERPOLATIONS = {
    cv2.INTER_NEAREST,
    cv2.INTER_LINEAR,
    cv2.INTER_CUBIC,
    cv2.INTER_AREA,
    cv2.INTER_LANCZOS4,
}


@dataclass(frozen=True)
class CropInput:
    """Crop image and optional source information for dataset preparation.

    ``image`` may be a uint8 RGB array or a readable image path. Bounding box
    values use ``(x, y, width, height)``; original image dimensions use
    ``(width, height)``.
    """

    image: RGBImage | str | Path
    object_id: int | None = None
    original_image_filename: str | None = None
    crop_filename: str | None = None
    bounding_box: tuple[int, int, int, int] | None = None
    original_image_dimensions: tuple[int, int] | None = None
    class_label: str | None = None


CropValue: TypeAlias = RGBImage | str | Path | CroppedObject | CropInput


@dataclass(frozen=True)
class CropMetadata:
    """Standardized metadata associated with one validated RGB crop."""

    object_id: int
    original_image_filename: str | None
    crop_filename: str
    bounding_box: tuple[int, int, int, int] | None
    crop_width: int
    crop_height: int
    source_crop_width: int
    source_crop_height: int
    original_image_dimensions: tuple[int, int] | None
    class_label: str | None = None
    timestamp: str | None = None
    duplicate_of: int | None = None


@dataclass(frozen=True)
class PreparedCrop:
    """A validated RGB crop with its associated metadata."""

    image: RGBImage
    metadata: CropMetadata


@dataclass(frozen=True)
class DatasetStatistics:
    """Summary statistics for valid prepared crops and skipped invalid items."""

    crop_count: int
    invalid_crop_count: int
    duplicate_crop_count: int
    average_crop_size: tuple[float, float]
    minimum_crop_size: tuple[int, int] | None
    maximum_crop_size: tuple[int, int] | None
    average_aspect_ratio: float | None
    minimum_aspect_ratio: float | None
    maximum_aspect_ratio: float | None


@dataclass(frozen=True)
class RGBCropDataset:
    """Prepared crop collection and validation counts."""

    crops: tuple[PreparedCrop, ...]
    invalid_crop_count: int = 0
    duplicate_crop_count: int = 0


def validate_crop(image: NDArray[np.generic]) -> RGBImage:
    """Validate and return a non-empty uint8 RGB crop without modifying it.

    Raises:
        TypeError: If the image is not a NumPy uint8 array.
        ValueError: If dimensions are empty or the image does not have three
            RGB channels.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("crop must be a NumPy RGB array")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("crop must have RGB dimensions (height, width, 3)")
    if image.shape[0] == 0 or image.shape[1] == 0 or image.size == 0:
        raise ValueError("crop cannot be empty")
    if image.dtype != np.uint8:
        raise TypeError("crop must have dtype uint8")
    return image


def resize_crop(
    image: NDArray[np.generic],
    output_size: tuple[int, int],
    *,
    preserve_aspect_ratio: bool = True,
    letterbox: bool = False,
    interpolation: int = cv2.INTER_AREA,
    padding_color: tuple[int, int, int] = (0, 0, 0),
) -> RGBImage:
    """Resize an RGB crop, optionally preserving aspect ratio and letterboxing.

    ``output_size`` is ``(width, height)``. When preserving aspect ratio with
    ``letterbox=False``, the returned image fits inside that size and can have
    smaller dimensions. When letterboxing, the result has exactly the target
    size and unused pixels use ``padding_color``.

    Raises:
        TypeError: If image or settings have unsupported types.
        ValueError: If dimensions, interpolation, or padding color is invalid.
    """
    source = validate_crop(image)
    width, height = _validate_output_size(output_size)
    if not isinstance(preserve_aspect_ratio, bool) or not isinstance(letterbox, bool):
        raise TypeError("preserve_aspect_ratio and letterbox must be booleans")
    if isinstance(interpolation, bool) or not isinstance(interpolation, int):
        raise TypeError("interpolation must be a supported OpenCV interpolation constant")
    if interpolation not in _INTERPOLATIONS:
        raise ValueError("unsupported interpolation method")
    _validate_color(padding_color)

    source_height, source_width = source.shape[:2]
    if preserve_aspect_ratio:
        scale = min(width / source_width, height / source_height)
        resized_width = max(1, min(width, int(round(source_width * scale))))
        resized_height = max(1, min(height, int(round(source_height * scale))))
    else:
        resized_width, resized_height = width, height
    resized = cv2.resize(
        source,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    if not letterbox:
        return resized

    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = padding_color
    offset_x = (width - resized_width) // 2
    offset_y = (height - resized_height) // 2
    canvas[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized
    return canvas


def prepare_rgb_crops(
    crops: Sequence[CropValue],
    *,
    output_size: tuple[int, int] | None = None,
    preserve_aspect_ratio: bool = True,
    letterbox: bool = False,
    interpolation: int = cv2.INTER_AREA,
    padding_color: tuple[int, int, int] = (0, 0, 0),
    original_image_filename: str | None = None,
    skip_invalid: bool = True,
    detect_duplicates: bool = True,
    include_timestamp: bool = False,
    output_dir: str | Path | None = None,
    image_format: str = "png",
    jpeg_quality: int = 95,
    png_compression: int = 3,
) -> RGBCropDataset:
    """Validate, standardize, and optionally export a collection of RGB crops.

    Items may be RGB arrays, image paths, :class:`CropInput` values, or
    :class:`~src.segmentation.crop_objects.CroppedObject` values. Invalid
    items are logged and skipped by default; set ``skip_invalid=False`` to
    raise immediately. Exact pixel duplicates are marked in metadata but kept
    in the output unless callers choose to exclude them later.

    Args:
        crops: Input crop collection; an empty collection is valid.
        output_size: Optional target ``(width, height)`` for resizing.
        preserve_aspect_ratio: Keep crop geometry when resizing.
        letterbox: Pad fitted images to exact output dimensions.
        interpolation: Supported OpenCV interpolation constant.
        padding_color: RGB color for letterbox pixels.
        original_image_filename: Default source image filename in metadata.
        skip_invalid: Log and skip invalid crops instead of raising.
        detect_duplicates: Mark exact duplicates using SHA-256 pixel hashes.
        include_timestamp: Attach a UTC timestamp to each crop record.
        output_dir: Optional dataset root. Creates ``crops/`` and
            ``metadata/`` and exports images, CSV, JSON, manifest, and stats.
        image_format: PNG or JPEG for saved crop files.
        jpeg_quality: JPEG quality from 0 through 100.
        png_compression: PNG compression from 0 through 9.

    Returns:
        An :class:`RGBCropDataset` containing prepared crops and counts.

    Raises:
        TypeError: If the collection or configuration types are invalid.
        ValueError: If configuration values are invalid or an item is invalid
            while ``skip_invalid`` is false.
        OSError: If dataset files cannot be written.
    """
    if not isinstance(crops, Sequence) or isinstance(crops, (str, bytes)):
        raise TypeError("crops must be a sequence of RGB crops")
    _validate_prepare_options(
        output_size,
        preserve_aspect_ratio,
        letterbox,
        interpolation,
        padding_color,
        skip_invalid,
        detect_duplicates,
        include_timestamp,
    )
    _normalize_format(image_format)
    _validate_encoding(jpeg_quality, png_compression)
    if original_image_filename is not None and not isinstance(original_image_filename, str):
        raise TypeError("original_image_filename must be a string or None")

    prepared: list[PreparedCrop] = []
    invalid_count = 0
    duplicate_count = 0
    seen_hashes: dict[str, int] = {}
    timestamp = _timestamp() if include_timestamp else None
    for index, item in enumerate(crops):
        try:
            crop_input = _coerce_crop_input(item, index, original_image_filename)
            source_image = _load_rgb(crop_input.image)
            source_height, source_width = source_image.shape[:2]
            image = (
                resize_crop(
                    source_image,
                    output_size,
                    preserve_aspect_ratio=preserve_aspect_ratio,
                    letterbox=letterbox,
                    interpolation=interpolation,
                    padding_color=padding_color,
                )
                if output_size is not None
                else np.ascontiguousarray(source_image).copy()
            )
            digest = hashlib.sha256(memoryview(image)).hexdigest()
            duplicate_of = seen_hashes.get(digest) if detect_duplicates else None
            if detect_duplicates and digest not in seen_hashes:
                seen_hashes[digest] = crop_input.object_id
            if duplicate_of is not None:
                duplicate_count += 1
            height, width = image.shape[:2]
            crop_filename = crop_input.crop_filename or f"image_{index + 1:04d}.png"
            metadata = CropMetadata(
                object_id=crop_input.object_id,
                original_image_filename=crop_input.original_image_filename,
                crop_filename=crop_filename,
                bounding_box=crop_input.bounding_box,
                crop_width=width,
                crop_height=height,
                source_crop_width=source_width,
                source_crop_height=source_height,
                original_image_dimensions=crop_input.original_image_dimensions,
                class_label=crop_input.class_label,
                timestamp=timestamp,
                duplicate_of=duplicate_of,
            )
            prepared.append(PreparedCrop(image=image, metadata=metadata))
        except (TypeError, ValueError, OSError) as exc:
            invalid_count += 1
            _LOGGER.warning("Skipping invalid crop at index %d: %s", index, exc)
            if not skip_invalid:
                raise ValueError(f"invalid crop at index {index}: {exc}") from exc

    dataset = RGBCropDataset(tuple(prepared), invalid_count, duplicate_count)
    if output_dir is not None:
        dataset = export_dataset(
            dataset,
            output_dir,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            png_compression=png_compression,
        )
    return dataset


def export_metadata(
    crops: Sequence[PreparedCrop],
    output_path: str | Path,
    *,
    file_format: str | None = None,
) -> Path:
    """Export crop metadata as CSV or JSON.

    Format is inferred from ``.csv`` or ``.json`` when omitted. JSON stores
    bounding boxes and image dimensions as arrays; CSV serializes these fields
    as JSON strings for easy round-tripping.
    """
    _validate_prepared_crops(crops)
    path = Path(output_path)
    selected_format = file_format or path.suffix.lstrip(".")
    if not isinstance(selected_format, str):
        raise TypeError("metadata format must be 'csv' or 'json'")
    normalized = selected_format.lower()
    if normalized not in ("csv", "json"):
        raise ValueError("metadata format must be 'csv' or 'json'")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(crop.metadata) for crop in crops]
    if normalized == "json":
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    else:
        fields = list(CropMetadata.__dataclass_fields__)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                row["bounding_box"] = json.dumps(row["bounding_box"])
                row["original_image_dimensions"] = json.dumps(
                    row["original_image_dimensions"]
                )
                writer.writerow(row)
    return path


def generate_dataset_statistics(
    dataset: RGBCropDataset | Sequence[PreparedCrop],
) -> DatasetStatistics:
    """Compute counts, crop-size ranges, and aspect-ratio summary statistics."""
    if isinstance(dataset, RGBCropDataset):
        crops = dataset.crops
        invalid_count = dataset.invalid_crop_count
        duplicate_count = dataset.duplicate_crop_count
    else:
        _validate_prepared_crops(dataset)
        crops = dataset
        invalid_count = 0
        duplicate_count = sum(crop.metadata.duplicate_of is not None for crop in crops)
    sizes = [(crop.metadata.crop_width, crop.metadata.crop_height) for crop in crops]
    ratios = [width / height for width, height in sizes if height > 0]
    if sizes:
        average_size = (
            float(np.mean([size[0] for size in sizes])),
            float(np.mean([size[1] for size in sizes])),
        )
        minimum_size = (min(size[0] for size in sizes), min(size[1] for size in sizes))
        maximum_size = (max(size[0] for size in sizes), max(size[1] for size in sizes))
    else:
        average_size = (0.0, 0.0)
        minimum_size = maximum_size = None
    return DatasetStatistics(
        crop_count=len(crops),
        invalid_crop_count=invalid_count,
        duplicate_crop_count=duplicate_count,
        average_crop_size=average_size,
        minimum_crop_size=minimum_size,
        maximum_crop_size=maximum_size,
        average_aspect_ratio=float(np.mean(ratios)) if ratios else None,
        minimum_aspect_ratio=min(ratios) if ratios else None,
        maximum_aspect_ratio=max(ratios) if ratios else None,
    )


def export_dataset(
    dataset: RGBCropDataset,
    output_dir: str | Path,
    *,
    image_format: str = "png",
    jpeg_quality: int = 95,
    png_compression: int = 3,
) -> RGBCropDataset:
    """Save a prepared crop dataset, metadata, manifest, and statistics.

    Returns a dataset whose crop metadata names the saved image files.
    """
    if not isinstance(dataset, RGBCropDataset):
        raise TypeError("dataset must be an RGBCropDataset")
    normalized_format = _normalize_format(image_format)
    _validate_encoding(jpeg_quality, png_compression)
    root = Path(output_dir)
    image_dir = root / "crops"
    metadata_dir = root / "metadata"
    image_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    extension = "jpg" if normalized_format == "jpeg" else "png"
    saved_crops: list[PreparedCrop] = []
    used_names: set[str] = set()
    for crop in dataset.crops:
        filename = Path(crop.metadata.crop_filename).name
        if not filename:
            raise ValueError("crop_filename must not be empty")
        filename = f"{Path(filename).stem}.{extension}"
        if filename in used_names:
            raise ValueError(f"duplicate output crop filename: {filename}")
        used_names.add(filename)
        path = image_dir / filename
        encoded = cv2.cvtColor(crop.image, cv2.COLOR_RGB2BGR)
        params = (
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            if normalized_format == "jpeg"
            else [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
        )
        if not cv2.imwrite(str(path), encoded, params):
            raise OSError(f"could not save crop image: {path}")
        saved_crops.append(
            replace(crop, metadata=replace(crop.metadata, crop_filename=filename))
        )
    saved_dataset = replace(dataset, crops=tuple(saved_crops))
    export_metadata(saved_dataset.crops, metadata_dir / "crops.csv")
    export_metadata(saved_dataset.crops, metadata_dir / "crops.json")
    manifest = [
        {"object_id": crop.metadata.object_id, "filename": crop.metadata.crop_filename}
        for crop in saved_dataset.crops
    ]
    (metadata_dir / "image_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    stats = asdict(generate_dataset_statistics(saved_dataset))
    (metadata_dir / "dataset_statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return saved_dataset


def create_crop_grid(
    crops: Sequence[PreparedCrop],
    *,
    columns: int = 4,
    cell_size: tuple[int, int] = (160, 160),
    preserve_aspect_ratio: bool = True,
    background: tuple[int, int, int] = (24, 24, 24),
    show_ids: bool = True,
) -> RGBImage:
    """Create a thumbnail grid for visual review without changing stored crops."""
    _validate_prepared_crops(crops)
    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 1:
        raise ValueError("columns must be a positive integer")
    width, height = _validate_output_size(cell_size)
    _validate_color(background)
    if not isinstance(show_ids, bool) or not isinstance(preserve_aspect_ratio, bool):
        raise TypeError("show_ids and preserve_aspect_ratio must be booleans")
    if not crops:
        return np.full((1, 1, 3), background, dtype=np.uint8)
    rows = (len(crops) + columns - 1) // columns
    grid = np.full((rows * height, columns * width, 3), background, dtype=np.uint8)
    for index, crop in enumerate(crops):
        thumb = resize_crop(
            crop.image,
            (width, height),
            preserve_aspect_ratio=preserve_aspect_ratio,
            letterbox=True,
            interpolation=cv2.INTER_AREA,
            padding_color=background,
        )
        row, column = divmod(index, columns)
        y, x = row * height, column * width
        grid[y : y + height, x : x + width] = thumb
        if show_ids:
            cv2.putText(
                grid,
                str(crop.metadata.object_id),
                (x + 5, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return grid


def _coerce_crop_input(
    item: CropValue,
    index: int,
    default_original_filename: str | None,
) -> CropInput:
    if isinstance(item, CropInput):
        crop_input = item
    elif isinstance(item, CroppedObject):
        meta = item.metadata
        crop_input = CropInput(
            image=item.image,
            object_id=meta.object_id,
            original_image_filename=default_original_filename,
            crop_filename=meta.filename,
            bounding_box=(meta.bbox_x, meta.bbox_y, meta.bbox_width, meta.bbox_height),
            original_image_dimensions=(meta.original_image_width, meta.original_image_height),
        )
    elif isinstance(item, (np.ndarray, str, Path)):
        source_path = Path(item) if isinstance(item, (str, Path)) else None
        crop_input = CropInput(
            image=item,
            original_image_filename=default_original_filename,
            crop_filename=source_path.name if source_path else None,
        )
    else:
        raise TypeError("crop must be an RGB array, image path, CropInput, or CroppedObject")
    object_id = index if crop_input.object_id is None else crop_input.object_id
    if isinstance(object_id, bool) or not isinstance(object_id, int) or object_id < 0:
        raise ValueError("object_id must be a non-negative integer")
    if crop_input.class_label is not None and not isinstance(crop_input.class_label, str):
        raise TypeError("class_label must be a string or None")
    if crop_input.bounding_box is not None:
        _validate_bbox(crop_input.bounding_box)
    dimensions = crop_input.original_image_dimensions
    if dimensions is not None:
        _validate_dimensions(dimensions)
        if crop_input.bounding_box is not None:
            x, y, width, height = crop_input.bounding_box
            image_width, image_height = dimensions
            if x + width > image_width or y + height > image_height:
                raise ValueError("bounding_box exceeds original image dimensions")
    original_name = crop_input.original_image_filename or default_original_filename
    if original_name is not None and not isinstance(original_name, str):
        raise TypeError("original_image_filename must be a string or None")
    if crop_input.crop_filename is not None and not isinstance(crop_input.crop_filename, str):
        raise TypeError("crop_filename must be a string or None")
    return replace(
        crop_input,
        object_id=object_id,
        original_image_filename=original_name,
    )


def _load_rgb(image: RGBImage | str | Path) -> RGBImage:
    if isinstance(image, (str, Path)):
        path = Path(image)
        loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if loaded is None:
            raise ValueError(f"could not read crop image: {path}")
        if loaded.ndim != 3 or loaded.shape[2] != 3:
            raise ValueError(f"crop image must contain three color channels: {path}")
        if loaded.dtype != np.uint8:
            raise TypeError(f"crop image must have dtype uint8: {path}")
        return cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
    return validate_crop(image)


def _validate_prepare_options(
    output_size: tuple[int, int] | None,
    preserve_aspect_ratio: bool,
    letterbox: bool,
    interpolation: int,
    padding_color: tuple[int, int, int],
    skip_invalid: bool,
    detect_duplicates: bool,
    include_timestamp: bool,
) -> None:
    if output_size is not None:
        _validate_output_size(output_size)
    flags = (
        preserve_aspect_ratio,
        letterbox,
        skip_invalid,
        detect_duplicates,
        include_timestamp,
    )
    if any(not isinstance(value, bool) for value in flags):
        raise TypeError("preparation flags must be booleans")
    if isinstance(interpolation, bool) or not isinstance(interpolation, int):
        raise TypeError("interpolation must be an OpenCV integer constant")
    if interpolation not in _INTERPOLATIONS:
        raise ValueError("unsupported interpolation method")
    _validate_color(padding_color)


def _validate_output_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, tuple) or len(size) != 2:
        raise TypeError("output_size must be a (width, height) tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in size):
        raise TypeError("output_size dimensions must be integers")
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("output_size dimensions must be positive")
    return size


def _validate_bbox(box: tuple[int, int, int, int]) -> None:
    if not isinstance(box, tuple) or len(box) != 4:
        raise TypeError("bounding_box must be an (x, y, width, height) tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in box):
        raise TypeError("bounding_box values must be integers")
    if box[0] < 0 or box[1] < 0 or box[2] <= 0 or box[3] <= 0:
        raise ValueError("bounding_box coordinates and dimensions are invalid")


def _validate_dimensions(dimensions: tuple[int, int]) -> None:
    if not isinstance(dimensions, tuple) or len(dimensions) != 2:
        raise TypeError("original_image_dimensions must be a (width, height) tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in dimensions):
        raise TypeError("original image dimensions must be integers")
    if dimensions[0] <= 0 or dimensions[1] <= 0:
        raise ValueError("original image dimensions must be positive")


def _validate_color(color: tuple[int, int, int]) -> None:
    if not isinstance(color, tuple) or len(color) != 3:
        raise TypeError("padding color must be an RGB integer tuple")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in color):
        raise TypeError("padding color values must be integers")
    if any(value < 0 or value > 255 for value in color):
        raise ValueError("padding color values must be between 0 and 255")


def _validate_encoding(jpeg_quality: int, png_compression: int) -> None:
    if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int):
        raise TypeError("jpeg_quality must be an integer from 0 through 100")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be from 0 through 100")
    if isinstance(png_compression, bool) or not isinstance(png_compression, int):
        raise TypeError("png_compression must be an integer from 0 through 9")
    if not 0 <= png_compression <= 9:
        raise ValueError("png_compression must be from 0 through 9")
def _normalize_format(image_format: str) -> str:
    if not isinstance(image_format, str):
        raise TypeError("image_format must be 'png' or 'jpeg'")
    normalized = image_format.lower()
    if normalized == "jpg":
        normalized = "jpeg"
    if normalized not in ("png", "jpeg"):
        raise ValueError("image_format must be 'png' or 'jpeg'")
    return normalized


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_prepared_crops(crops: object) -> None:
    if not isinstance(crops, (list, tuple)):
        raise TypeError("crops must be a list or tuple of PreparedCrop values")
    for crop in crops:
        if not isinstance(crop, PreparedCrop):
            raise TypeError("crops must contain only PreparedCrop values")
        validate_crop(crop.image)
        if not isinstance(crop.metadata, CropMetadata):
            raise TypeError("prepared crop metadata must be CropMetadata")
        if crop.image.shape[:2] != (crop.metadata.crop_height, crop.metadata.crop_width):
            raise ValueError("prepared crop dimensions do not match metadata")
