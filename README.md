# Waste Classification and Sorting System

A modular Python 3.12+ project for classical waste-object localization and RGB
crop preparation, with scaffolds for comparing classical, deep-learning, and
hybrid classification and producing disposal recommendations.

## Architecture

See the [architecture specification](docs/Waste_Classification_System_Architecture.md),
[project overview](docs/Project_Overview.md), and
[implementation notes](docs/architecture-notes.md). Application code is under
`src/`.

## Setup

Create an environment and install the project (including development tools):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
```

Large PyTorch wheels can be platform-specific; choose the appropriate
installation source for your hardware if needed. No model weights or datasets
are downloaded by this scaffold.

## Finalized classical image pipeline

```text
RGB Image
    → Preprocessing
    → Adaptive Gaussian Thresholding
    → Morphological Operations
    → Contour Detection
    → Bounding Box Extraction
    → Crop Objects from Original RGB Image
    → Original RGB Crops
    → Feature Extraction / Deep Learning Classifier
```

Threshold and morphology outputs are localization data only. Bounding boxes
are applied to the preserved original RGB image, and resulting crops retain
their original color, texture, and pixel values. The `src.preprocessing` and
`src.preprocessing`, `src.segmentation`, and `src.classification` implement
localization, RGB crop extraction, and crop dataset validation/export. Feature
extraction, classifiers, recommendation, and full UI workflows remain
incremental scaffolds.

After obtaining a cleaned binary mask and its matching original RGB image,
objects can be detected and cropped like this:

```python
from src.segmentation import (
    crop_objects,
    detect_contours,
    extract_bounding_boxes,
    filter_contours,
)

contours = filter_contours(detect_contours(clean_mask), min_area=300)
boxes = extract_bounding_boxes(original_rgb, contours)
crops = crop_objects(
    original_rgb,
    boxes,
    padding_enabled=True,
    padding_size=8,
    output_dir="outputs/crops",
)
```

Run `python examples/bounding_boxes_demo.py MASK.png RGB_IMAGE` for box
visualizations. Run `python examples/crop_objects_demo.py MASK.png RGB_IMAGE`
to save object crops and a contact sheet. Run
`python examples/rgb_crop_dataset_demo.py CROP_DIR` to validate, standardize,
and export RGB crop data with metadata and a preview grid.

## Project layout

- `src/`: application code, split by responsibility.
- `src/classification/`: validation, optional resizing, metadata, and dataset export for RGB crops.
- `configs/`: YAML configuration and recommendation rules.
- `datasets/`: raw, interim, and processed local data.
- `examples/`: runnable preprocessing, localization, and crop demonstrations.
- `models/`: local model checkpoints.
- `outputs/`: generated reports, figures, and object crops.
- `tests/`: unit tests for implemented processing stages and future integration tests.

## Configuration

YAML defaults live in `configs/`; do not store credentials or personal data in
tracked configuration.

## Interactive preprocessing workbench

Launch the Streamlit interface from the repository root to inspect uploaded
images through enhancement, adaptive thresholding, morphology, contour
filtering, bounding boxes, and RGB crop extraction:

```bash
streamlit run src/ui/app.py
```

The sidebar exposes the supported stage settings. The Stage explorer shows
intermediate images and adjacent-stage comparisons; Masks, crops & metadata
includes artifact downloads. Object crops are always extracted from the
original uploaded RGB image.
