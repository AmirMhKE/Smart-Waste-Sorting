"""Extract boxes from mask contours and save RGB localization overlays.

Run ``python examples/bounding_boxes_demo.py MASK.png RGB_IMAGE [OUTPUT_DIR]``.
The contour stage has no stable file serialization format yet, so this example
loads the morphology mask and runs detection/filtering before box extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.segmentation.bounding_boxes import (
    draw_bounding_boxes,
    draw_rotated_boxes,
    extract_bounding_boxes,
)
from src.segmentation.contour_detection import (
    detect_contours,
    draw_contours,
    filter_contours,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="cleaned binary morphology mask")
    parser.add_argument("rgb_image", type=Path, help="original RGB image")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("outputs/bounding_boxes"),
    )
    args = parser.parse_args()

    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(str(args.rgb_image), cv2.IMREAD_COLOR)
    if mask is None:
        parser.error(f"could not load binary mask: {args.mask}")
    if bgr is None:
        parser.error(f"could not load RGB image: {args.rgb_image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mask.shape != rgb.shape[:2]:
        parser.error("binary mask and RGB image must have the same dimensions")

    contours = filter_contours(detect_contours(mask), min_area=300)
    boxes = extract_bounding_boxes(rgb, contours, include_rotated=True)
    contour_view = draw_contours(rgb, contours, color=(255, 165, 0))
    box_view = draw_bounding_boxes(rgb, boxes)
    rotated_view = draw_rotated_boxes(rgb, boxes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "original_rgb.png": rgb,
        "contours.png": contour_view,
        "bounding_boxes.png": box_view,
        "rotated_boxes.png": rotated_view,
    }
    for filename, image in outputs.items():
        cv2.imwrite(
            str(args.output_dir / filename),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        )
    print(f"Extracted {len(boxes)} crop-ready boxes to {args.output_dir}")


if __name__ == "__main__":
    main()
