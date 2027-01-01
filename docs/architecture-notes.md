# Architecture notes and implementation status

## Canonical image pipeline

`src.preprocessing.pipeline.PreprocessingPipeline` is the single backend entry
point for image preprocessing and object localization. It accepts a
`PreprocessingConfig` dataclass and returns a `PreprocessingResult`; the result
contains a named `StageRecord` for every image stage, contour decisions,
crop-size statistics, accepted RGB/mask crops, and run metadata.

```text
Original RGB
  → Noise Reduction → Contrast Enhancement → Color Space Conversion
  → Threshold / Segmentation → Morphological Processing → Edge Detection
  → Contour Extraction → Contour Filtering → Crop Size Filtering
  → Object Cropping → Final Preprocessed Objects
```

The independently reusable stages live in `noise_reduction.py`, `contrast.py`,
`color_space.py`, `threshold.py`, `morphology.py`, `edge_detection.py`,
`contours.py`, `contour_filter.py`, `crop_filter.py`, and `crop_objects.py`.
Contour and crop filters retain rejection reasons. Crops always use the
preserved source RGB image; their masks and metadata are returned alongside.

## Configuration and UI

All stage parameters are represented by `PreprocessingConfig`. Project defaults
are in the `preprocessing` section of `configs/default.yaml` and are loaded via
`src.utils.config.load_preprocessing_config`. Streamlit may override these
values with saved sidebar preferences, then calls the same
`PreprocessingPipeline` used by scripts and backend callers. The UI contains
image loading, controls, visualizations, and exports only; image processing
logic remains in the backend stage modules.

Run the workbench with `streamlit run src/ui/app.py`. Run the complete pipeline
from Python with:

```python
from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import load_preprocessing_config

result = PreprocessingPipeline(load_preprocessing_config()).process(rgb_image)
```

## Other project modules

- `src.segmentation`: lower-level contour, box, morphology, and crop utilities
  reused by pipeline stages.
- `src.classification`: RGB crop dataset validation, organization, and export.
- `src.features`, `src.classifiers`, `src.deep_learning`, `src.hybrid`,
  `src.recommendation`, `src.evaluation`, and `src.explainability`: downstream
  project components that remain in development.
- Dataset files, model weights, and generated outputs are local artifacts and
  are not part of the source distribution.

Python 3.12+ and project dependencies are declared in `pyproject.toml`.
