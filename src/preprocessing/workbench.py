"""Backward-compatible names for the canonical preprocessing pipeline.

New code should import directly from :mod:`src.preprocessing.pipeline`.
"""

from .pipeline import ObjectCrop, ProcessingStage, StageRecord
from .pipeline import PreprocessingConfig as WorkbenchConfig
from .pipeline import PreprocessingPipeline as PreprocessingWorkbench
from .pipeline import PreprocessingResult as WorkbenchResult

__all__ = [
    "ObjectCrop",
    "PreprocessingWorkbench",
    "ProcessingStage",
    "StageRecord",
    "WorkbenchConfig",
    "WorkbenchResult",
]
