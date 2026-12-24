
# Waste Classification System Architecture

## 1. System Architecture

```text
Input Image
        │
        ▼
Image Acquisition
        │
        ▼
Image Preprocessing
        │
        ▼
Object Segmentation
        │
        ▼
Object Extraction
        │
        ▼
Approach Selection
 ┌─────────┬──────────┬──────────┐
 │         │          │
 ▼         ▼          ▼
Classical  Deep      Hybrid
Pipeline   Learning  Pipeline
 │         │          │
 └─────────┴──────────┘
        │
        ▼
Prediction
        │
        ▼
Rule-Based Recommendation
        │
        ▼
Visualization
```

## 2. Project Modules

### Dataset Module
**Responsibilities**
- Dataset download and organization
- Train/Validation/Test split
- Data augmentation
- Dataset integrity checks

**Libraries**
- pathlib
- pandas
- shutil
- albumentations
- torchvision

---

### Image Processing Module

**Operations**
- Gaussian Blur
- Histogram Equalization
- CLAHE
- Color Space Conversion
- Thresholding
- Morphological Operations
- Edge Detection

**Libraries**
- OpenCV
- NumPy
- scikit-image

---

### Segmentation Module

**Responsibilities**
- Connected Components
- Contour Detection
- Watershed (optional)
- Blob Analysis

**Output**
- Binary Mask
- Bounding Box
- Region Properties
- Cropped Object

---

### Feature Extraction Module (Classical)

- Color Histogram
- Hu Moments
- Haralick Texture
- Local Binary Pattern (LBP)
- Shape Features

**Libraries**
- OpenCV
- scikit-image
- mahotas (optional)

---

### Classical Machine Learning Module

Algorithms:
- SVM
- Random Forest
- KNN

**Library**
- scikit-learn

---

### Deep Learning Module

Supported Models:
- ResNet18
- EfficientNet-B0
- MobileNetV3
- ConvNeXt-Tiny (optional)

**Libraries**
- PyTorch
- torchvision
- timm

---

### Hybrid Module

```text
RGB Image
    │
    ▼
Contrast Enhancement
    │
    ▼
CLAHE
    │
    ▼
Noise Reduction
    │
    ▼
Color Enhancement
    │
    ▼
ResNet18
```

---

### Recommendation Engine

Responsibilities:
- Waste Type Identification
- Recycling Recommendation
- Disposal Bin Selection
- Rule-Based Decision Making

Libraries:
- Python
- JSON
- YAML

---

### Explainability Module

- Grad-CAM
- Intermediate Processing Results
- Feature Visualization

Libraries:
- grad-cam
- matplotlib

---

### Evaluation Module

**Classification Metrics**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Detection Metrics**
- IoU
- Detection Precision
- Detection Recall

**Performance Metrics**
- Inference Time
- Memory Usage
- Model Size

---

### User Interface Module

Framework:
- Streamlit

Features:
- Image Upload
- Model Selection
- Performance Comparison
- Intermediate Result Visualization
- Grad-CAM Visualization
- Statistics Dashboard

## 3. Python Library Stack

| Module | Libraries |
|---------|-----------|
| Image Processing | OpenCV, NumPy, scikit-image |
| Feature Extraction | OpenCV, scikit-image |
| Classical ML | scikit-learn |
| Deep Learning | PyTorch, torchvision, timm |
| Data Augmentation | albumentations |
| Visualization | Matplotlib, Plotly |
| Explainability | grad-cam |
| User Interface | Streamlit |
| Dataset | pandas, pathlib |
| Utilities | tqdm, rich, loguru, pydantic |

## 4. Suggested Directory Structure

```text
project/
├── datasets/
├── configs/
├── docs/
├── models/
├── notebooks/
├── outputs/
├── src/
│   ├── preprocessing/
│   ├── segmentation/
│   ├── features/
│   ├── classifiers/
│   ├── recommendation/
│   ├── evaluation/
│   ├── visualization/
│   └── ui/
└── tests/
```
