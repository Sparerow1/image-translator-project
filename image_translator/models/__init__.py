"""Typed data models shared across the pipeline (dataclasses, no Qt, no torch)."""

from __future__ import annotations

from .enums import (
    SOURCE_LANG,
    Orientation,
    RegionKind,
    SourceLang,
    Stage,
    TargetLang,
)
from .geometry import BBox
from .job import JobResult, TranslationJob
from .regions import (
    OCRResult,
    Page,
    RegionCrop,
    TextRegion,
    TranslatedRegion,
    TranslationResult,
)
from .translation import (
    EntryType,
    GlossaryEntry,
    GlossaryHit,
    PageContext,
    QAIssue,
    QAResult,
    QAType,
)

__all__ = [
    "SOURCE_LANG",
    "BBox",
    "EntryType",
    "GlossaryEntry",
    "GlossaryHit",
    "JobResult",
    "OCRResult",
    "Orientation",
    "Page",
    "PageContext",
    "QAIssue",
    "QAResult",
    "QAType",
    "RegionCrop",
    "RegionKind",
    "SourceLang",
    "Stage",
    "TargetLang",
    "TextRegion",
    "TranslatedRegion",
    "TranslationJob",
    "TranslationResult",
]
