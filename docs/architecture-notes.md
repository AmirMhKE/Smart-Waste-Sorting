# Architecture notes and implementation status

- Application code lives under `src/`; the distribution metadata is named
  `waste-classification-system` and requires Python 3.12 or newer.
- Preprocessing functions use non-empty `uint8` grayscale or RGB NumPy arrays.
  RGB means red, green, blue channel order.
- `PreprocessingPipeline` composes noise reduction, brightness correction, and
  contrast enhancement. Manual mode runs enabled configured steps; adaptive
  mode selects processing regions using per-image assessment.
- `AdaptiveGaussianThreshold` is a separate classical localization stage. It
  accepts the preprocessed grayscale or RGB image, supports binary and inverse
  binary output and optional rectangular ROI processing, and does not perform
  feature extraction or classification.
- The threshold result is for localization only. Keep the original RGB image
  for cropping detected objects and passing those crops to classifiers.
- `src.segmentation.morphology` implements erosion, dilation, opening, closing,
  gradient, top hat, and black hat for binary uint8 masks. Its pipeline runs
  enabled operations in configured order.
- `src.segmentation.contour_detection` detects and filters OpenCV contours,
  computes geometric statistics, and draws debug overlays.
- `src.segmentation.bounding_boxes` creates crop-ready axis-aligned boxes from
  contour arrays, with optional rotated-box geometry and configurable filters.
  Its drawing helpers preserve the input RGB image.
- `src.segmentation.crop_objects` extracts padded or unpadded RGB crops from
  the original image, generates crop metadata, optionally saves crops, and
  provides crop-region/contact-sheet visualization utilities.
- `src.classification.rgb_crop_dataset` validates and organizes RGB crops.
  Resizing and letterboxing are optional; the default path preserves crop
  pixels. Dataset export writes images, metadata, a manifest, and statistics.
- Outside a selected threshold ROI, the output retains the corresponding
  grayscale input pixels. Inside the ROI, it contains thresholded values.
- Segmentation stages through RGB object cropping are implemented. Feature
  extraction, classical classifiers, deep-learning models, hybrid inference,
  recommendations, evaluation, and explainability remain scaffolds. The
  Streamlit UI is also a minimal scaffold.
- `examples/adaptive_threshold_demo.py` demonstrates the preprocessing call
  and saves separate original RGB, preprocessed RGB, and localization-mask
  images under `outputs/adaptive_threshold/` by default.
- `configs/default.yaml` provides initial path, classification, and
  segmentation settings. `configs/recommendations.yaml` is illustrative and
  must be checked against the deployment region's waste rules.
- Dataset split policy, augmentation transforms, model checkpoint format, and
  inference data contracts remain undecided or unimplemented. Dataset files,
  checkpoints, and generated outputs are local artifacts and are not included
  in the repository.
- Heavy scientific and ML dependencies are declared in `pyproject.toml`.
  Platform-specific PyTorch wheel selection is left to the environment.
