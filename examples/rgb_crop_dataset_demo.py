"""Validate, standardize, export, and preview previously extracted RGB crops.

Run ``python examples/rgb_crop_dataset_demo.py CROP_DIR [OUTPUT_DIR]``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.classification.rgb_crop_dataset import create_crop_grid, prepare_rgb_crops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop_dir", type=Path, help="directory containing RGB crop images")
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("datasets/interim/rgb_crops"),
    )
    args = parser.parse_args()
    if not args.crop_dir.is_dir():
        parser.error(f"crop directory does not exist: {args.crop_dir}")

    paths = sorted(
        path
        for path in args.crop_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    dataset = prepare_rgb_crops(
        paths,
        output_size=(224, 224),
        preserve_aspect_ratio=True,
        letterbox=True,
        output_dir=args.output_dir,
        include_timestamp=True,
    )
    preview = create_crop_grid(dataset.crops, columns=4, cell_size=(224, 224))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.output_dir / "metadata" / "crop_preview.png"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    print(
        f"Prepared {len(dataset.crops)} crops; skipped {dataset.invalid_crop_count}; "
        f"preview saved to {preview_path}"
    )


if __name__ == "__main__":
    main()
