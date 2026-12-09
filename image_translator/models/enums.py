"""Enumerations shared across the pipeline.

The app translates Japanese manga only, so the source language is fixed to
:attr:`SourceLang.JA` (see :data:`SOURCE_LANG`) and is never user-selectable.
"""

from __future__ import annotations

from enum import Enum


class SourceLang(str, Enum):
    """Source language of the input pages (Japanese manga only)."""

    JA = "ja"


class TargetLang(str, Enum):
    """User-selected target language; selects the glossary collection."""

    ZH = "zh"  # Chinese (Simplified)
    EN = "en"


class Stage(str, Enum):
    """Pipeline stages that have user-selectable models in the registry."""

    DETECTION = "detection"
    OCR = "ocr"
    RESTORATION = "restoration"
    TRANSLATION = "translation"


class Orientation(str, Enum):
    """Text orientation of a region; trusted from the detector, not inferred in UI."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class RegionKind(str, Enum):
    """Whether a region is dialogue or sound-effect text."""

    DIALOGUE = "dialogue"
    SFX = "sfx"


SOURCE_LANG = SourceLang.JA
"""The fixed source language: every job translates Japanese manga."""
