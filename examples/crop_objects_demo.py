"""Extract original RGB crops from contours found in a binary mask.

Run ``python examples/crop_objects_demo.py MASK.png RGB_IMAGE [OUTPUT_DIR]``.
Contours and boxes are regenerated from the mask because these intermediate
objects do not have a persisted serialization format in the project yet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.segmentation.bounding_boxes import draw_bounding_boxes, extract_bounding_boxes
from src.segmentation.contour_detection import detect_contours, filter_contours
from src.segmentation.crop_objects import create_contact_sheet, crop_objects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="cleaned binary localization mask")
    parser.add_argument("rgb_image", type=Path, help="original RGB image")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("outputs/crops"),
    )
    args = parser.parse_args()

    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(str(args.rgb_image), cv2.IMREAD_COLOR)
    if mask is None:
        parser.error(f"could not load binary mask: {args.mask}")
    if bgr is None:
        parser.error(f"could not load RGB image: {args.rgb_image}")
    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mask.shape != original_rgb.shape[:2]:
        parser.error("binary mask and RGB image must have the same dimensions")

    contours = filter_contours(detect_contours(mask), min_area=300)
    boxes = extract_bounding_boxes(original_rgb, contours)
    crops = crop_objects(
        original_rgb,
        boxes,
        padding_enabled=True,
        padding_size=8,
        output_dir=args.output_dir / "objects",
        include_timestamp=True,
    )
    annotated_rgb = draw_bounding_boxes(original_rgb, boxes)
    contact_sheet = create_contact_sheet(crops, columns=3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(args.output_dir / "original_rgb.png"),
        cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(args.output_dir / "bounding_boxes.png"),
        cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(args.output_dir / "crop_contact_sheet.png"),
        cv2.cvtColor(contact_sheet, cv2.COLOR_RGB2BGR),
    )
    print(f"Saved {len(crops)} RGB crops and visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
