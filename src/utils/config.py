"""Load project configuration and typed preprocessing defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML project configuration mapping."""
    config_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    )
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError("project configuration must contain a YAML mapping")
    return value


def load_preprocessing_config(path: str | Path | None = None):
    """Return the pipeline dataclass populated from ``preprocessing`` YAML.

    The import is local so general project configuration loading does not
    create a module import cycle with the preprocessing package.
    """
    from src.preprocessing.pipeline import PreprocessingConfig

    values = load_config(path).get("preprocessing", {})
    if not isinstance(values, dict):
        raise ValueError("preprocessing configuration must be a YAML mapping")
    return PreprocessingConfig(**values)
