# Waste Classification System Architecture

## 1. System overview

The Python project is organized under `src/`. Its canonical preprocessing and
localization path accepts an RGB image, extracts geometrically valid object
crops, and makes all intermediate results available to downstream
classification and visualization. The Streamlit workbench invokes that same
backend pipeline.

## 2. Canonical preprocessing data flow

```text
Input RGB Image ─────────────────────────────────────────────────────────┐
  │                                                                      │
  ▼                                                                      │
Noise Reduction → Contrast Enhancement → Color Space Conversion          │
  → Threshold / Segmentation → Morphological Processing → Edge Detection  │
  → Contour Extraction → Contour Filtering → Crop Size Filtering         │
  → Object Cropping ◄────────────────────────────────────────────────────┘
  → Final Preprocessed RGB Objects
```

`PreprocessingPipeline` orchestrates these stages in order. Each image stage
stores its output, elapsed time, and effective parameters. The structured
`PreprocessingResult` also contains raw and accepted contours, rejected
contours with reasons, crop-size filter counts, RGB/mask crops, and processing
metadata. Crops are cut from the preserved original RGB image; threshold,
morphology, and edge images are localization aids.

Crop-size constraints are inclusive: width and height must each fall between
their configured minimum and maximum. Size filtering runs after geometric
contour filtering and before cropping. Metadata records width and height
rejection counts and individual rejection reasons.

## 3. Package responsibilities

| Package or module | Responsibility and state |
| --- | --- |
| `src.preprocessing.pipeline` | Canonical configuration, orchestration, stage timings, and structured result. |
| `src.preprocessing.noise_reduction` | Gaussian, median, bilateral, and no-op noise reduction. |
| `src.preprocessing.contrast` | None, histogram equalization, and CLAHE enhancement. |
| `src.preprocessing.color_space` | RGB, BGR, grayscale, HSV, LAB, YCrCb, and channel selection. |
| `src.preprocessing.threshold` | Manual, Otsu, adaptive mean, and adaptive Gaussian segmentation. |
| `src.preprocessing.morphology` | Configurable opening, closing, erosion, and dilation. |
| `src.preprocessing.edge_detection` | Canny, Sobel, Scharr, and no-op edge stage. |
| `src.preprocessing.contours` | OpenCV contour retrieval and diagnostic drawing. |
| `src.preprocessing.contour_filter` | Area, aspect-ratio, solidity, and circularity rules. |
| `src.preprocessing.crop_filter` | Independent minimum and maximum crop width/height filtering. |
| `src.preprocessing.crop_objects` | Original RGB crops, binary masks, and crop metadata. |
| `src.segmentation` | Lower-level morphology, contour, bounding-box, and cropping utilities. |
| `src.classification` | RGB crop dataset validation, organization, and export. |
| `src.ui` | Streamlit upload, configuration, visualization, and export; no image algorithms. |
| `src.utils.config` | YAML configuration loading. |
| `src.features`, `src.classifiers`, `src.deep_learning`, `src.hybrid` | Downstream feature and classifier components under development. |
| `src.recommendation`, `src.evaluation`, `src.explainability` | System components under development. |

## 4. Configuration and execution

Every pipeline parameter is represented in `PreprocessingConfig` and has a
default in the `preprocessing` section of `configs/default.yaml`. Load these
defaults through `load_preprocessing_config`. Applications can create or
override a dataclass instance without changing stage code.

```python
from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import load_preprocessing_config

pipeline = PreprocessingPipeline(load_preprocessing_config())
result = pipeline.process(rgb_image)
```

Launch the workbench from the repository root using
`streamlit run src/ui/app.py`. Streamlit passes its current configuration to
the backend pipeline and renders the returned stage records and metadata.

## 5. Directory layout

```text
project/
├── configs/                  # YAML defaults and saved Streamlit preferences
├── datasets/                 # local datasets
├── docs/
├── examples/
├── models/                   # local checkpoints
├── outputs/                  # generated results
├── src/
│   ├── classification/
│   ├── classifiers/
│   ├── dataset/
│   ├── deep_learning/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   ├── hybrid/
│   ├── preprocessing/        # canonical pipeline and stage modules
│   ├── recommendation/
│   ├── segmentation/
│   ├── ui/
│   ├── utils/
│   └── visualization/
└── tests/
```

Python and package dependencies are declared in `pyproject.toml`. Dataset
content, model checkpoints, and generated outputs remain local artifacts.
