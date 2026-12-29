# Waste Classification System Architecture

## 1. System overview

The repository is a Python package under `src/`. Its intended system accepts an
RGB image, locates one or more waste objects with classical computer vision,
classifies crops with a selected approach, and formats recommendations and
visualizations. Most downstream components remain interfaces or scaffolds; the
implemented preprocessing stage is described in the status section below.

## 2. Multi-object data flow

```text
Input RGB Image
       │
       ▼
PreprocessingPipeline (RGB or grayscale, uint8)
       │
       ├──────────────► Preserve RGB image for later object crops
       │
       ▼
Adaptive Gaussian Threshold (grayscale localization image)
       │
       ▼
Morphology (opening/closing and optional operators)
       │
       ▼
Contour detection and filtering
       │
       ▼
Bounding boxes
       │
       ▼
Crop Objects (original RGB image and bounding boxes)
       │
       ▼
Original RGB Crops
       │
       ▼
Classical features + classifier, deep model, or hybrid path
       │
       ▼
Recommendations and visualization
```

The threshold image is only an intermediate localization aid. It is not model
input and does not replace the source RGB image. Adaptive Gaussian thresholding
converts RGB input to grayscale, supports binary and inverse binary polarity,
and can restrict processing to a rectangular ROI. Pixels outside an ROI retain
their grayscale values. The mask is intended for later morphology and contour
localization.

## 3. Package responsibilities

| Package | Responsibility and current state |
| --- | --- |
| `src.preprocessing` | Image validation and luminance helpers; noise, brightness, and contrast operations; manual/adaptive preprocessing pipeline; adaptive Gaussian thresholding. Implemented. |
| `src.segmentation` | Binary morphology, contour detection/filtering/statistics/visualization, bounding-box extraction/filtering/visualization, and RGB object cropping are implemented. |
| `src.classification` | Validates and organizes original RGB crops, optionally standardizes dimensions, tracks metadata, exports datasets, and summarizes crop statistics. Implemented. |
| `src.features` | Intended color, shape, and texture feature extraction. Scaffold. |
| `src.classifiers` | Intended classical estimators such as SVM, random forest, and KNN. Scaffold. |
| `src.deep_learning` | Intended transfer-learning model factory. Scaffold. |
| `src.hybrid` | Intended enhancement plus deep-learning flow. Scaffold. |
| `src.dataset` | Intended dataset organization and reproducible splits. Scaffold. |
| `src.recommendation` | Intended waste type and disposal recommendation rules. Scaffold. |
| `src.evaluation` | Intended classification and detection metrics. Scaffold. |
| `src.explainability` | Intended Grad-CAM and related visual explanations. Scaffold. |
| `src.visualization` | Intended result and intermediate-stage views. Scaffold. |
| `src.ui` | Streamlit entry point; currently a minimal application scaffold. |
| `src.utils` | Configuration and logging helpers. |

## 4. Preprocessing and localization contracts

`src.preprocessing.operations` accepts non-empty `uint8` grayscale arrays with
shape `(height, width)` or RGB arrays with shape `(height, width, 3)`. Color
conversion uses the RGB channel order. The existing `PreprocessingPipeline`
applies configured noise, brightness, and contrast steps in order; adaptive
mode can select regions using image assessment. The separate
`AdaptiveGaussianThreshold` operation takes the preprocessed image and returns
a same-size grayscale/binary image for object localization.

`src.segmentation.morphology` accepts non-empty 2-D `uint8` masks containing
only 0 and 255. It provides erosion, dilation, opening, closing, morphological
gradient, top hat, and black hat operations with rectangle, ellipse, and cross
kernels. `MorphologyPipeline` applies enabled operators in its configured
order. The resulting mask is intended for later contour and bounding-box
extraction.

`src.segmentation.bounding_boxes` associates each contour with an
axis-aligned crop rectangle and box statistics. Optional rotated rectangles
include angle, dimensions, and four corners. Extraction checks that contour
coordinates fit the RGB image and supports size, area, and aspect-ratio
filters. Visualization draws on a copy, preserving the source RGB image.

`src.segmentation.crop_objects` extracts each validated axis-aligned box from
the original RGB image, optionally adding clipped padding and saving PNG or
JPEG files. PNG preserves pixels losslessly; JPEG is available when smaller
files are preferred. Each crop is paired with metadata. Cropping never uses
the binary localization image; RGB channel values are retained in memory for
later classification.

`src.classification.rgb_crop_dataset` validates those RGB arrays or readable
crop files, marks exact duplicates, and can resize with aspect preservation
and letterboxing. By default it makes no pixel changes. It can export images
under `crops/`, CSV and JSON metadata, an image manifest, and dataset
statistics under `metadata/`.

`src.segmentation.contour_detection` detects OpenCV contours with configurable
retrieval and approximation modes, filters by geometry, and computes area,
perimeter, axis-aligned and rotated boxes, centroid, convex hull, aspect ratio,
extent, and solidity. Drawing helpers return annotated copies for debugging.

The classifier path retains the original RGB source independently of the
threshold output. Bounding boxes select regions from that RGB source, so color
and texture remain available to feature extraction or a deep model.

## 5. Configuration and artifacts

`configs/default.yaml` contains initial project, path, classification, and
segmentation defaults. `configs/recommendations.yaml` contains illustrative
recommendation data and requires validation for the deployment region. Dataset
content, model weights, and generated outputs are local artifacts under
`datasets/`, `models/`, and `outputs/`; they are not shipped with the source.

## 6. Dependencies

The project metadata in `pyproject.toml` declares Python 3.12+, OpenCV, NumPy,
scikit-image, scikit-learn, PyTorch, torchvision, timm, Albumentations,
Matplotlib, Plotly, Streamlit, and supporting packages. PyTorch installation
may need a platform-specific wheel selected for the target environment.

## 7. Directory layout

```text
project/
├── configs/
├── datasets/                 # raw, interim, processed local data
├── docs/
├── examples/                 # runnable demonstrations
├── models/                   # local checkpoints
├── outputs/                  # generated figures and reports
├── src/
│   ├── classification/
│   ├── classifiers/
│   ├── dataset/
│   ├── deep_learning/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   ├── hybrid/
│   ├── preprocessing/
│   ├── recommendation/
│   ├── segmentation/
│   ├── ui/
│   ├── utils/
│   └── visualization/
└── tests/
```
