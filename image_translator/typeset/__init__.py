"""High-fidelity typesetting: style analysis, layout, render."""

from __future__ import annotations

from .engine import TypesetEngine, estimate_char_limit
from .font_analyzer import StyleProfile, analyze_region
from .layout import FontResolver, LayoutResult, layout_text

__all__ = [
    "FontResolver",
    "LayoutResult",
    "StyleProfile",
    "TypesetEngine",
    "analyze_region",
    "estimate_char_limit",
    "layout_text",
]
