"""Save individual and combined morphology results for a binary mask.

Run ``python examples/morphology_demo.py MASK.png [OUTPUT_DIR]``. The input
should be the binary output from adaptive Gaussian thresholding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.segmentation.morphology import (
    MorphologyPipeline,
    closing,
    gradient,
    opening,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="adaptive threshold binary image")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("outputs/morphology"),
    )
    args = parser.parse_args()

    source = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if source is None:
        parser.error(f"could not load mask: {args.mask}")

    opened = opening(source, kernel_shape="ellipse", kernel_size=5)
    closed = closing(source, kernel_shape="ellipse", kernel_size=5)
    edges = gradient(source, kernel_shape="ellipse", kernel_size=5)
    cleaned = MorphologyPipeline(
        opening=True,
        closing=True,
        kernel_shape="ellipse",
        kernel_size=5,
        operation_order=("opening", "closing"),
    ).process(source)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "thresholded.png": source,
        "opening.png": opened,
        "closing.png": closed,
        "gradient.png": edges,
        "cleaned_mask.png": cleaned,
    }
    for filename, image in outputs.items():
        cv2.imwrite(str(args.output_dir / filename), image)
    print(f"Saved threshold, individual operations, and cleaned mask to {args.output_dir}")


if __name__ == "__main__":
    main()
