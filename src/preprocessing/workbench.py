"""Configurable, inspectable preprocessing pipeline for waste images.

The workbench keeps every intermediate array and per-stage timing in a typed
result. Input and object crops use RGB; OpenCV's native channel order is used
only inside explicitly named color conversions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from src.segmentation.crop_objects import CropMetadata
from src.segmentation.contour_detection import compute_contour_statistics, detect_contours

Image = NDArray[np.uint8]


class ProcessingStage(Protocol):
    """Interface implemented by independently replaceable processing stages."""
    name: str
    def process(self, image: Image, context: dict[str, Any]) -> Image: ...


@dataclass
class StageRecord:
    """Output, duration, and effective settings for one stage."""
    name: str
    image: Image
    elapsed_ms: float
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectCrop:
    """Original RGB object crop and its corresponding localized binary mask."""
    image: Image
    mask: Image
    metadata: CropMetadata
    area: float
    aspect_ratio: float
    solidity: float
    circularity: float


@dataclass(frozen=True)
class ContourRejection:
    """A contour rejected by geometry or crop bounds, with explainable reasons."""
    contour_index: int
    bbox: tuple[int, int, int, int]
    reasons: tuple[str, ...]


@dataclass
class WorkbenchConfig:
    """All user-facing controls for a preprocessing run."""
    noise_method: str = "bilateral"
    noise_kernel: int = 5
    gaussian_sigma: float = 1.0
    bilateral_color_sigma: float = 50.0
    bilateral_space_sigma: float = 50.0
    border_type: str = "reflect101"
    contrast_method: str = "clahe"
    clip_limit: float = 2.0
    tile_grid_size: int = 8
    color_space: str = "Grayscale"
    channel: str = "All"
    threshold_method: str = "Otsu"
    threshold_value: int = 127
    block_size: int = 21
    threshold_c: float = 4.0
    invert: bool = False
    opening: bool = True
    closing: bool = True
    erosion: bool = False
    dilation: bool = False
    kernel_shape: str = "Ellipse"
    kernel_size: int = 5
    iterations: int = 1
    edge_method: str = "None"
    canny_low: int = 60
    canny_high: int = 150
    sobel_kernel: int = 3
    contour_mode: str = "External"
    min_area: float = 100.0
    max_area: float = 0.0
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float = 100.0
    min_solidity: float = 0.0
    min_circularity: float = 0.0
    min_crop_width: int = 1
    min_crop_height: int = 1
    max_crop_width: int = 4096
    max_crop_height: int = 4096
    crop_padding: int = 0


@dataclass
class WorkbenchResult:
    """Full pipeline result, including intermediate images and object crops."""
    original: Image
    stages: dict[str, StageRecord]
    contours: list[NDArray[np.int32]]
    filtered_contours: list[NDArray[np.int32]]
    rejected_contours: list[ContourRejection]
    crops: list[ObjectCrop]
    metadata: dict[str, Any]


def _gray(image: Image) -> Image:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()


@dataclass(frozen=True)
class CropSizeFilteringStage:
    """Keep contours whose bounding rectangle fits configured crop dimensions."""
    min_width: int = 1
    min_height: int = 1
    max_width: int = 4096
    max_height: int = 4096

    def __post_init__(self) -> None:
        """Validate inclusive integer size bounds."""
        values = (self.min_width, self.min_height, self.max_width, self.max_height)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values):
            raise ValueError("crop size limits must be positive integers")
        if self.min_width > self.max_width or self.min_height > self.max_height:
            raise ValueError("minimum crop dimensions cannot exceed maximum dimensions")

    def process(self, contours: list[NDArray[np.int32]]) -> tuple[list[NDArray[np.int32]], list[ContourRejection]]:
        """Return accepted contours and rejected contours with all size reasons."""
        accepted: list[NDArray[np.int32]] = []
        rejected: list[ContourRejection] = []
        for index, contour in enumerate(contours):
            x, y, width, height = cv2.boundingRect(contour)
            reasons = []
            if width < self.min_width: reasons.append("Width below minimum threshold")
            if height < self.min_height: reasons.append("Height below minimum threshold")
            if width > self.max_width: reasons.append("Width above maximum threshold")
            if height > self.max_height: reasons.append("Height above maximum threshold")
            if reasons:
                rejected.append(ContourRejection(index, (x, y, width, height), tuple(reasons)))
            else:
                accepted.append(contour)
        return accepted, rejected


class PreprocessingWorkbench:
    """Execute configurable denoise through object crop stages in order."""
    def __init__(self, config: WorkbenchConfig | None = None) -> None:
        self.config = config or WorkbenchConfig()

    def _record(self, records: dict[str, StageRecord], name: str, fn: Any, source: Image, **params: Any) -> Image:
        start = perf_counter()
        output = fn()
        records[name] = StageRecord(name, output, (perf_counter() - start) * 1000, params)
        return output

    def process(self, rgb: Image) -> WorkbenchResult:
        """Run the full pipeline and return all intermediate results."""
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("rgb must be a non-empty uint8 RGB image")
        c = self.config
        original = rgb.copy()
        records: dict[str, StageRecord] = {"Original Image": StageRecord("Original Image", original, 0.0, {})}
        border = {"constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE, "reflect": cv2.BORDER_REFLECT, "reflect101": cv2.BORDER_REFLECT_101}[c.border_type.lower()]
        def noise() -> Image:
            if c.noise_method == "None": return original.copy()
            if c.noise_method == "Gaussian Blur": return cv2.GaussianBlur(original, (c.noise_kernel, c.noise_kernel), c.gaussian_sigma, borderType=border)
            if c.noise_method == "Median Blur": return cv2.medianBlur(original, c.noise_kernel)
            return cv2.bilateralFilter(original, c.noise_kernel, c.bilateral_color_sigma, c.bilateral_space_sigma, borderType=border)
        denoised = self._record(records, "Noise Reduction", noise, original, method=c.noise_method, kernel=c.noise_kernel, sigma=c.gaussian_sigma, border=c.border_type)
        def contrast() -> Image:
            if c.contrast_method == "None": return denoised.copy()
            gray = _gray(denoised)
            if c.contrast_method == "Histogram Equalization":
                if denoised.ndim == 2:
                    return cv2.equalizeHist(denoised)
                lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
                lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            clahe = cv2.createCLAHE(c.clip_limit, (c.tile_grid_size, c.tile_grid_size))
            if denoised.ndim == 2: return clahe.apply(denoised)
            lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB); lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        enhanced = self._record(records, "Contrast Enhancement", contrast, denoised, method=c.contrast_method, clip_limit=c.clip_limit, tile_grid_size=c.tile_grid_size)
        def convert() -> Image:
            modes = {"RGB": None, "BGR": cv2.COLOR_RGB2BGR, "Grayscale": cv2.COLOR_RGB2GRAY, "HSV": cv2.COLOR_RGB2HSV, "LAB": cv2.COLOR_RGB2LAB, "YCrCb": cv2.COLOR_RGB2YCrCb}
            out = enhanced.copy() if modes[c.color_space] is None else cv2.cvtColor(enhanced, modes[c.color_space])
            if c.channel != "All" and out.ndim == 3:
                out = out[:, :, int(c.channel)]
            return out
        converted = self._record(records, "Color Space", convert, enhanced, color_space=c.color_space, channel=c.channel)
        gray = _gray(converted)
        typ = cv2.THRESH_BINARY_INV if c.invert else cv2.THRESH_BINARY
        def threshold() -> Image:
            if c.threshold_method == "Manual Binary": _, out = cv2.threshold(gray, c.threshold_value, 255, typ)
            elif c.threshold_method == "Otsu": _, out = cv2.threshold(gray, 0, 255, typ | cv2.THRESH_OTSU)
            elif c.threshold_method == "Adaptive Mean": out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, typ, c.block_size, c.threshold_c)
            else: out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, typ, c.block_size, c.threshold_c)
            return out
        binary = self._record(records, "Threshold", threshold, gray, method=c.threshold_method, threshold=c.threshold_value, block_size=c.block_size, c=c.threshold_c, invert=c.invert)
        def morphology() -> Image:
            shape = {"Rectangle": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}[c.kernel_shape]
            kernel = cv2.getStructuringElement(shape, (c.kernel_size, c.kernel_size))
            result = binary.copy()
            for enabled, operation in (
                (c.opening, cv2.MORPH_OPEN),
                (c.closing, cv2.MORPH_CLOSE),
                (c.erosion, cv2.MORPH_ERODE),
                (c.dilation, cv2.MORPH_DILATE),
            ):
                if enabled:
                    result = cv2.morphologyEx(result, operation, kernel, iterations=c.iterations)
            return result
        mask = self._record(records, "Morphology", morphology, binary, opening=c.opening, closing=c.closing, erosion=c.erosion, dilation=c.dilation, shape=c.kernel_shape, kernel_size=c.kernel_size, iterations=c.iterations)
        def edges() -> Image:
            if c.edge_method == "None": return mask.copy()
            if c.edge_method == "Canny": return cv2.Canny(gray, c.canny_low, c.canny_high)
            if c.edge_method == "Sobel":
                x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=c.sobel_kernel); y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=c.sobel_kernel)
                return cv2.convertScaleAbs(cv2.magnitude(x, y))
            return cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_32F, 1, 0))
        edge = self._record(records, "Edge Detection", edges, mask, method=c.edge_method, canny_low=c.canny_low, canny_high=c.canny_high, sobel_kernel=c.sobel_kernel)
        contour_mode = {"External": cv2.RETR_EXTERNAL, "Tree": cv2.RETR_TREE, "List": cv2.RETR_LIST}[c.contour_mode]
        contour_source = mask if c.edge_method == "None" else np.where(edge > 0, 255, 0).astype(np.uint8)
        found = detect_contours(contour_source, retrieval_mode=contour_mode)
        geometric: list[NDArray[np.int32]] = []
        geometric_found_indices: list[int] = []
        stats = []
        rejected: list[ContourRejection] = []
        for contour_index, contour in enumerate(found):
            s = compute_contour_statistics(contour)
            circularity = (4 * np.pi * s.area / (s.perimeter ** 2)) if s.perimeter else 0.0
            x, y, width, height = s.bounding_rect
            if s.area < c.min_area or (c.max_area > 0 and s.area > c.max_area) or not c.min_aspect_ratio <= s.aspect_ratio <= c.max_aspect_ratio or s.solidity < c.min_solidity or circularity < c.min_circularity:
                rejected.append(ContourRejection(contour_index, s.bounding_rect, ("Failed contour filtering",)))
                continue
            geometric.append(contour); geometric_found_indices.append(contour_index); stats.append((s, circularity))

        size_stage = CropSizeFilteringStage(c.min_crop_width, c.min_crop_height, c.max_crop_width, c.max_crop_height)
        size_accepted, size_rejected = size_stage.process(geometric)
        size_rejected_indices = {item.contour_index for item in size_rejected}
        accepted_indices = {index for index in range(len(geometric)) if index not in size_rejected_indices}
        for item in size_rejected:
            rejected.append(ContourRejection(geometric_found_indices[item.contour_index], item.bbox, item.reasons))
        # Use accepted contour identities to preserve their matching statistics.
        filtered = size_accepted
        accepted_stats = [stats[index] for index in sorted(accepted_indices)]
        canvas = original.copy(); cv2.drawContours(canvas, found, -1, (255, 0, 0), 1)
        records["Contours"] = StageRecord("Contours", canvas, 0.0, {"retrieval": c.contour_mode, "count": len(found)})
        filtered_canvas = original.copy()
        for contour in filtered:
            cv2.drawContours(filtered_canvas, [contour], -1, (0, 255, 0), 2)
            x, y, width, height = cv2.boundingRect(contour)
            cv2.rectangle(filtered_canvas, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2)
        for item in rejected:
            contour = found[item.contour_index]
            cv2.drawContours(filtered_canvas, [contour], -1, (255, 0, 0), 2)
            if item.reasons != ("Failed contour filtering",):
                label = ", ".join({"Width below minimum threshold": "W < min", "Height below minimum threshold": "H < min", "Width above maximum threshold": "W > max", "Height above maximum threshold": "H > max"}.get(reason, reason) for reason in item.reasons)
                x, y, _, _ = item.bbox
                cv2.putText(filtered_canvas, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1, cv2.LINE_AA)
        records["Filtered Contours"] = StageRecord("Filtered Contours", filtered_canvas, 0.0, {"geometric_pass": len(geometric), "accepted": len(filtered), "min_crop_width": c.min_crop_width, "min_crop_height": c.min_crop_height, "max_crop_width": c.max_crop_width, "max_crop_height": c.max_crop_height})
        crops: list[ObjectCrop] = []
        for idx, (contour, (s, circularity)) in enumerate(zip(filtered, accepted_stats)):
            x, y, w, h = s.bounding_rect; pad = c.crop_padding
            x0, y0, x1, y1 = max(0, x-pad), max(0, y-pad), min(rgb.shape[1], x+w+pad), min(rgb.shape[0], y+h+pad)
            object_mask = np.zeros(rgb.shape[:2], dtype=np.uint8); cv2.drawContours(object_mask, [contour], -1, 255, -1)
            meta = CropMetadata(idx, x, y, w, h, x0, y0, x1-x0, y1-y0, rgb.shape[1], rgb.shape[0], (x0+(x1-x0)/2, y0+(y1-y0)/2), w*h)
            crops.append(ObjectCrop(rgb[y0:y1, x0:x1].copy(), object_mask[y0:y1, x0:x1].copy(), meta, s.area, s.aspect_ratio, s.solidity, float(circularity)))
        size_reason_counts = {"rejected_by_min_width": sum("Width below minimum threshold" in r.reasons for r in rejected), "rejected_by_min_height": sum("Height below minimum threshold" in r.reasons for r in rejected), "rejected_by_max_width": sum("Width above maximum threshold" in r.reasons for r in rejected), "rejected_by_max_height": sum("Height above maximum threshold" in r.reasons for r in rejected)}
        metadata = {"image_shape": list(rgb.shape), "total_contours": len(found), "passed_geometric_filter": len(geometric), **size_reason_counts, "failed_contour_filter": sum("Failed contour filtering" in r.reasons for r in rejected), "final_accepted_contours": len(filtered), "accepted_crops": len(crops), "crop_size_constraints": {"min_crop_width": c.min_crop_width, "min_crop_height": c.min_crop_height, "max_crop_width": c.max_crop_width, "max_crop_height": c.max_crop_height}, "rejected_contours": [{"contour_index": r.contour_index, "bbox": list(r.bbox), "reasons": list(r.reasons)} for r in rejected]}
        return WorkbenchResult(original, records, found, filtered, rejected, crops, metadata)
