# Waste Classification and Sorting System

A modular Python 3.12+ project scaffold for classifying waste, locating multiple objects in an image, comparing classical, deep learning, and hybrid approaches, and producing rule-based disposal recommendations.

## Architecture

See [the architecture specification](docs/Waste_Classification_System_Architecture.md) and [implementation notes](docs/architecture-notes.md). The importable application package is `image_processing_project` under `src/`.

## Setup

Create an environment and install the project (including development tools):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
cp .env.example .env
```

Large PyTorch wheels can be platform-specific; choose the appropriate installation source for your hardware if needed. No model weights or datasets are downloaded by this scaffold.

## Project layout

- `src/image_processing_project/`: importable application code, split by responsibility.
- `configs/`: YAML configuration and recommendation rules.
- `datasets/`: raw, interim, and processed data (kept out of version control).
- `models/`: local checkpoints (kept out of version control).
- `notebooks/`: exploratory work.
- `outputs/`: generated reports and figures (kept out of version control).
- `tests/`: automated checks and future unit/integration tests.

Modules currently contain documented interfaces and TODO markers. Business logic is intentionally incremental; begin with data contracts and implement one pipeline stage at a time. The shared multi-object path is acquisition → preprocessing → segmentation → crop extraction → selected classifier → recommendation → visualization.

## Configuration

Copy `.env.example` to `.env` for local path overrides. YAML defaults live in `configs/`; do not store credentials or personal data in tracked configuration.
