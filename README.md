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

## Canonical preprocessing pipeline

```text
RGB Image
    → Noise Reduction → Contrast Enhancement → Color Space Conversion
    → Threshold / Segmentation → Morphological Processing → Edge Detection
    → Contour Extraction → Contour Filtering → Crop Size Filtering
    → Object Cropping from Original RGB → Final Preprocessed Objects
```

`src.preprocessing.pipeline.PreprocessingPipeline` is the single source of
truth for this flow. It returns a `PreprocessingResult` with every stage image,
contour decisions, crop-size statistics, object crops, and processing metadata.
Threshold and morphology images are localization data; accepted crops are
always taken from the preserved original RGB image.

Run the complete pipeline using the project defaults:

```python
from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import load_preprocessing_config

result = PreprocessingPipeline(load_preprocessing_config()).process(rgb_image)
print(result.metadata)
for crop in result.final_objects:
    print(crop.metadata, crop.image.shape)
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

The complete pipeline defaults live in the `preprocessing` section of
`configs/default.yaml` and load into a typed `PreprocessingConfig`. Streamlit
overrides those defaults with its persistent sidebar settings.

## Interactive preprocessing workbench

Launch Streamlit from the repository root to configure and inspect the same
backend pipeline stage by stage:

```bash
streamlit run src/ui/app.py
```

The sidebar exposes pipeline configuration. Stage tabs show the backend's
intermediate outputs and timings; crop and download views use the structured
pipeline result. Object crops are extracted from the original uploaded RGB.
