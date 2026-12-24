# Architecture notes and assumptions

The architecture specifies capabilities and a suggested directory tree but does not define public APIs, dataset layouts, serialization formats, category labels, or exact dependency versions.

- The existing repository package name, `image_processing_project`, is retained for Python imports; distribution metadata uses `waste-classification-system`.
- Components omitted from the suggested tree (dataset, deep learning, hybrid, explainability, and utilities) are explicit subpackages because they are named responsibilities in the specification.
- Heavy scientific and ML dependencies are declared for a complete installation. Platform-specific PyTorch wheel selection is left to the environment.
- YAML is the initial human-editable configuration format. `configs/recommendations.yaml` is illustrative and must be checked against the deployment region's waste rules.
- Dataset split policy, augmentation transforms, model checkpoint format, and inference data contracts remain TODOs until implementation decisions are made.
- `datasets/`, `models/`, and generated `outputs/` are local artifact locations; source data and checkpoints are not included.
