"""Demonstrate thresholding as a localization stage while preserving RGB.

Run with ``python examples/adaptive_threshold_demo.py INPUT_IMAGE [OUTPUT_DIR]``.
The three output files are the original RGB image, preprocessed RGB image, and
the binary localization mask. Classifier crops must be cut from the preserved
RGB image, never from the threshold mask.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.preprocessing import (
    AdaptiveGaussianThreshold,
    PreprocessingPipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image path")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("outputs/adaptive_threshold"),
    )
    args = parser.parse_args()

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        parser.error(f"could not load image: {args.image}")
    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Configure the existing preprocessing stage. Empty manual steps preserve
    # pixels while keeping this call in the same pipeline slot as other runs.
    preprocessor = PreprocessingPipeline()
    preprocessed_rgb = preprocessor.process(original_rgb)
    mask = AdaptiveGaussianThreshold(block_size=21, c=4).apply(preprocessed_rgb)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(args.output_dir / "original_rgb.png"),
        cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(args.output_dir / "preprocessed_rgb.png"),
        cv2.cvtColor(preprocessed_rgb, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(str(args.output_dir / "localization_mask.png"), mask)
    print(f"Saved original RGB, preprocessed RGB, and localization mask to {args.output_dir}")
    print(
        "Use localization_mask.png for classical object localization; "
        "crop from original_rgb.png."
    )


if __name__ == "__main__":
    main()
