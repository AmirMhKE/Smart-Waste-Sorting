# Final Project Description: Intelligent Waste Classification and Sorting System

**English Title:** Intelligent Waste Classification and Sorting Using Classical Image Processing and Deep Learning

## 1. Project Overview

The goal of this project is to develop an intelligent system capable of receiving an image containing one or more waste objects, detecting each object individually, classifying each waste object into one of the predefined waste categories, and providing a recycling recommendation based on predefined rules.

Additionally, three different approaches will be implemented and compared in terms of accuracy, inference speed, and overall performance.

## 2. Implementation Approaches

The approaches below describe the project plan. The repository contains a
canonical configurable localization pipeline and scaffolds for most classifier
and system components; the complete classification approaches are still in
development.

### Approach 1: Classical Image Processing

This approach uses traditional image processing techniques:

- Histogram Analysis
- Noise Reduction
- Thresholding
- Segmentation
- Morphological Operations
- Edge Detection
- Color Processing
- BLOB Analysis

For multi-object images, the classical path uses the shared backend pipeline:
noise reduction, contrast enhancement, color conversion, thresholding,
morphology, edge detection, contour extraction and filtering, crop-size
filtering, and RGB cropping. Handcrafted color, shape, and texture features are computed
from those crops, with an SVM or another classical estimator used for waste
category classification. Feature extraction and classifier modules are
currently scaffolds.

### Approach 2: Deep Learning

This approach employs a pre-trained ResNet18 model using Transfer Learning. Instead of training a neural network from scratch, the pre-trained model is fine-tuned for waste classification.

The original RGB image, after standard preprocessing, is fed directly into the
model. For multi-object localization, the binary threshold image is only an
intermediate used to find crop coordinates. The classifier receives crops from
the original RGB image so color and texture information is preserved.

### Approach 3: Hybrid Approach

The planned hybrid path enhances RGB data with classical preprocessing before
classification by a deep model. Its implementation is currently a scaffold.

The objective is to investigate whether combining classical image processing with deep learning improves classification performance.

## 3. Multi-Object Waste Detection

Although the classifiers are trained using single-object images, the final system will also support images containing multiple waste objects.

The shared localization flow is implemented by
`src.preprocessing.pipeline.PreprocessingPipeline`. Its typed configuration is
loaded from `configs/default.yaml`, and its structured result retains all
intermediate images, contour decisions, crop-size statistics, and RGB object
crops. Crops come from the original RGB image and retain color and texture.
The `src.classification.rgb_crop_dataset` stage can validate, organize, and
optionally standardize these crops before downstream use. Feature extraction
and classifier modules remain planned.

This detection pipeline is shared across all three approaches and does not require training an additional object detection model.

It is assumed that the waste objects are reasonably separated and the background is relatively simple.

## 4. Datasets

Several publicly available waste datasets were investigated before selecting the final datasets for this project.

### RealWaste

The primary candidate dataset for this project.

**Features:**

- 4,752 RGB images
- 9 waste categories
- Real-world waste photographs
- Suitable for waste classification

Classes:

- Plastic
- Metal
- Glass
- Paper
- Cardboard
- Food Organics
- Vegetation
- Textile Trash
- Miscellaneous Trash

Official website:

https://archive.ics.uci.edu/dataset/908/realwaste

### TrashNet

A widely used benchmark dataset for waste classification.

**Features:**

- 2,527 images
- 6 waste categories
- Simple white background
- Ideal for benchmarking classical image processing algorithms
- Suitable for generating synthetic multi-object images

Official repository:

https://github.com/garythung/trashnet

### TACO (Trash Annotations in Context)

One of the most popular datasets for waste detection in natural environments.

**Features:**

- More than 1,500 real-world images
- Multiple waste objects per image
- Bounding box and segmentation annotations
- COCO annotation format
- Suitable for object detection and instance segmentation

Official repository:

https://github.com/pedropro/TACO

### WasteNet

An industrial-scale dataset developed for automated recycling systems.

**Features:**

- Images collected from real recycling facilities
- Suitable for waste classification and object detection
- Industrial conveyor belt scenarios

Official website:

https://recycleye.com/wastenet/

### ZeroWaste Dataset

A large-scale dataset designed for waste detection on recycling conveyor belts.

**Features:**

- Real recycling facility images
- Conveyor belt scenes
- Pixel-level annotations
- Suitable for semantic segmentation and object detection

Official repository:

https://github.com/RoySamy/ZeroWaste

### Roboflow Universe

Public repository of waste-related datasets.

Examples:

- Recycling Waste
- Conveyor Waste
- Garbage Detection
- Plastic Bottle Detection
- Trash Sorting

Official website:

https://universe.roboflow.com/search?q=waste

### Synthetic Multi-Object Dataset

Approximately 200–500 synthetic images will be generated by combining segmented single-object images while preserving realistic object scales, orientations, and partial occlusions.

These images will be used exclusively for evaluating multi-object detection and classification.

### Real Multi-Object Dataset

Approximately 30–50 real photographs containing multiple waste objects will be collected for evaluation under realistic conditions.

### Final Dataset Selection

After preliminary inspection and experiments, the current plan is:

- RealWaste as the primary classification dataset.
- TrashNet for benchmarking and synthetic image generation.
- Synthetic and real multi-object datasets for evaluation of the complete system.

## 5. System Output

For each detected object, the system displays:

- Predicted waste class
- Waste type (Wet or Dry)
- Recycling recommendation
- Classification confidence
- Top-3 predicted classes
- Recommended disposal bin
- Recycling/disposal suggestion
- Bounding box
- Low-confidence warning

A rule-based decision system generates recycling recommendations based on the predicted waste class and predefined recycling rules.

The confidence score should not be interpreted as the probability of recyclability.

For multi-object images, overall statistics are also presented.

## 6. Explainable AI

Grad-CAM is planned for deep learning models. The command-line preprocessing
example and Streamlit workbench both invoke the canonical pipeline and expose
its retained stage outputs. The broader explainability and visualization
modules remain in development.

The workbench displays intermediate preprocessing images, contour decisions,
crop metadata, and object masks. Future classifier and feature visualizations
will build on these structured pipeline outputs.

## 7. Evaluation

The three approaches are compared using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Inference Time
- Model Size
- Memory Usage

For multi-object detection:

- IoU
- Detection Precision
- Detection Recall

## 8. User Interface

The Streamlit preprocessing workbench uploads images, collects pipeline
configuration, invokes the canonical backend, and visualizes its intermediate
images, object crops, metrics, and metadata. It does not duplicate image
processing logic. Classification and performance-comparison screens remain
planned.

## 9. Technologies

- Python
- OpenCV
- NumPy
- Scikit-learn
- PyTorch
- Torchvision
- Matplotlib
- Streamlit
- Google Colab

## 10. Project Timeline

1. Dataset preparation
2. Classical approach
3. Deep learning approach
4. Hybrid approach
5. Performance comparison
6. Synthetic dataset generation
7. Multi-object detection
8. Rule-based decision system
9. User interface
10. Final testing and report

## Conclusion

The objective of this project is not merely to develop a waste classification model, but to design a comprehensive intelligent waste analysis system capable of object detection, waste classification, recycling recommendation, and decision support for waste sorting while providing a rigorous comparison between classical image processing and deep learning approaches.
