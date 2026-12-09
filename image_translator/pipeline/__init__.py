"""Pipeline stages and the PipelineOrchestrator."""

from __future__ import annotations

from .cropper import CropConfig, build_ocr_crops, build_restoration_mask, crop_region
from .export import export_image, output_path_for
from .furigana import FuriganaConfig, is_furigana_column, partition_furigana
from .orchestrator import JobState, PipelineOrchestrator, StageResult

__all__ = [
    "CropConfig",
    "FuriganaConfig",
    "JobState",
    "PipelineOrchestrator",
    "StageResult",
    "build_ocr_crops",
    "build_restoration_mask",
    "crop_region",
    "export_image",
    "is_furigana_column",
    "output_path_for",
    "partition_furigana",
]
