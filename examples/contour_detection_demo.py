"""Detect, filter, and visualize contours from a cleaned binary mask.

Run ``python examples/contour_detection_demo.py MASK.png RGB_IMAGE [OUTPUT_DIR]``.
The mask should come from morphology; annotations are drawn on a separate RGB
image so downstream object crops can still use the original pixels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.segmentation.contour_detection import (
    detect_contours,
    draw_contour_labels,
    draw_contours,
    filter_contours,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="cleaned binary mask")
    parser.add_argument("rgb_image", type=Path, help="original RGB image for visualization")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("outputs/contours"),
    )
    args = parser.parse_args()

    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(str(args.rgb_image), cv2.IMREAD_COLOR)
    if mask is None:
        parser.error(f"could not load binary mask: {args.mask}")
    if bgr is None:
        parser.error(f"could not load RGB image: {args.rgb_image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    raw = detect_contours(mask)
    accepted = filter_contours(raw, min_area=300, min_width=10, min_height=10)
    raw_view = draw_contours(rgb, raw, color=(255, 165, 0), thickness=2)
    filtered_view = draw_contours(rgb, accepted, color=(0, 255, 0), thickness=2)
    labeled_view = draw_contour_labels(rgb, accepted, color=(255, 0, 0))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = {
        "binary_input.png": mask,
        "raw_contours.png": cv2.cvtColor(raw_view, cv2.COLOR_RGB2BGR),
        "filtered_contours.png": cv2.cvtColor(filtered_view, cv2.COLOR_RGB2BGR),
        "contour_ids.png": cv2.cvtColor(labeled_view, cv2.COLOR_RGB2BGR),
    }
    for filename, image in images.items():
        cv2.imwrite(str(args.output_dir / filename), image)
    print(
        f"Found {len(raw)} contours, retained {len(accepted)}; "
        f"saved visualizations to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
