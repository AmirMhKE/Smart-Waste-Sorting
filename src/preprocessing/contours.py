"""Contour extraction and diagnostic drawing stage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from src.segmentation.contour_detection import detect_contours

Contour = NDArray[np.int32]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class ContourExtractionConfig:
    """OpenCV contour retrieval strategy."""

    retrieval: str = "External"


class ContourExtractionStage:
    """Extract contours from a binary localization image."""

    _MODES = {"External": cv2.RETR_EXTERNAL, "Tree": cv2.RETR_TREE, "List": cv2.RETR_LIST}

    def process(self, image: Image, config: ContourExtractionConfig) -> list[Contour]:
        """Return contours in OpenCV's native contour representation."""
        binary = np.where(image > 0, 255, 0).astype(np.uint8)
        return detect_contours(binary, retrieval_mode=self._MODES[config.retrieval])

    @staticmethod
    def draw(
        image: Image,
        contours: list[Contour],
        color: tuple[int, int, int],
        *,
        boxes: bool = False,
        thickness: int = 2,
    ) -> Image:
        """Draw contours and optional bounding rectangles onto an RGB copy."""
        output = image.copy()
        for contour in contours:
            cv2.drawContours(output, [contour], -1, color, thickness)
            if boxes:
                x, y, width, height = cv2.boundingRect(contour)
                cv2.rectangle(output, (x, y), (x + width - 1, y + height - 1), color, thickness)
        return output
