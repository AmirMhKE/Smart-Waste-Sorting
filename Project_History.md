# Project History

## 2027-01-01 — Established the canonical preprocessing pipeline

- Replaced the former manual/adaptive pipeline entry point with the structured
  `PreprocessingPipeline` and `PreprocessingConfig` API.
- Split denoising, contrast, color conversion, thresholding, morphology, edge
  detection, contour extraction/filtering, crop-size filtering, and object
  cropping into reusable stage modules.
- Routed Streamlit and the command-line example through the backend pipeline.
- Added YAML defaults for the full pipeline and updated current architecture
  documentation. Earlier entries below record historical implementation state.

## 2026-12-27 15:51:41 UTC — Implemented the preprocessing pipeline

This entry records the preprocessing work completed earlier in this session.
The timestamp is when this history entry was written; the code changes predate
this log entry.

- Replaced the preprocessing scaffold in `src/preprocessing/operations.py` with
  shared validation for `uint8` RGB and grayscale NumPy arrays, ROI mask
  validation, ROI blending, and luminance conversion helpers.
- Added `src/preprocessing/noise.py` with configurable Gaussian, median, and
  bilateral noise reduction. Operations accept optional masks and preserve
  pixels outside the selected region.
- Added `src/preprocessing/brightness.py` with exposure statistics for mean
  luminance and dark/bright pixel fractions, plus bounded gamma-based brightness
  correction and a mild CLAHE detail pass for RGB images.
- Added `src/preprocessing/contrast.py` with luminance contrast statistics and
  conditional CLAHE, histogram equalization, or gamma enhancement. RGB
  enhancement operates on luminance to limit color shifts; optional masks
  restrict the pixels replaced in the output.
- Added `src/preprocessing/pipeline.py` with ordered `PreprocessingStep`
  configurations and a `PreprocessingPipeline` interface to add, enable, disable,
  and reorder operations.
- Updated `src/preprocessing/__init__.py` to export the public preprocessing
  functions and pipeline classes.
- Reviewed the diff with `git diff --check`; it passed. Automated tests were
  not run.

## 2026-12-27 16:07:50 UTC — Added adaptive image assessment and preprocessing

- Added `src/preprocessing/assessment.py` with configurable quality thresholds,
  whole-image and tiled exposure/contrast measurements, and a robust noise
  estimate based on Laplacian median absolute deviation in low-gradient areas.
- Added an `ImageAssessment` result with per-operation ROI masks and a list of
  recommended operations, so callers can inspect why an image may need work.
- Extended `PreprocessingPipeline` with an adaptive mode. It assesses the
  current image before each enabled operation, skips operations with no selected
  regions, and supports the existing step order and enable/disable controls.
- Added feathered regional blending to reduce visible boundaries between
  corrected and unaffected areas. Explicit step masks can further restrict an
  automatically selected region.
- Kept manual mode available and unchanged in behavior. Adaptive mode defaults
  to noise reduction, brightness correction, then contrast enhancement, with
  each step applied only when its assessment identifies a candidate region.
- Updated package exports to expose the assessment configuration, assessment
  result, and `assess_image` function.
- Ran `git diff --check`; it passed. Automated tests were not run.
