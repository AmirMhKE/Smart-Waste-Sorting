"""Run the canonical end-to-end preprocessing pipeline on one image.

Run ``python examples/adaptive_threshold_demo.py INPUT_IMAGE [OUTPUT_DIR]``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import load_preprocessing_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image path")
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("outputs/preprocessing"))
    args = parser.parse_args()
    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        parser.error(f"could not load image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = PreprocessingPipeline(load_preprocessing_config()).process(rgb)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, record in result.stages.items():
        output = record.image
        if output.ndim == 3:
            output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(args.output_dir / f"{name.lower().replace(' ', '_')}.png"), output)
    for crop in result.crops:
        cv2.imwrite(
            str(args.output_dir / f"object_{crop.metadata.object_id:04d}.png"),
            cv2.cvtColor(crop.image, cv2.COLOR_RGB2BGR),
        )
    print(f"Saved {len(result.stages)} stages and {len(result.crops)} crops to {args.output_dir}")


if __name__ == "__main__":
    main()
