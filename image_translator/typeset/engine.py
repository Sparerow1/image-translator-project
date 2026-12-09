"""Typeset engine: render translated text into restored bubble regions.

Composites onto an already-inpainted page. For each region it analyzes the
source style, lays out the translation, and draws it (with an outline when the
original lettering had one). ``char_limit`` estimates feed the translator's
soft length hints (``PLAN.md`` typeset length).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..models.enums import Orientation
from ..models.geometry import BBox
from ..models.regions import TranslatedRegion
from .font_analyzer import StyleProfile, analyze_region
from .layout import FontResolver, LayoutResult, layout_text

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


def _target_orientation(target_lang: str) -> Orientation:
    """Layout direction for the translated text.

    English and Simplified Chinese are typeset horizontally in v1. Kept as a
    function so a future vertical target is a one-line change.
    """
    return Orientation.HORIZONTAL


def estimate_char_limit(bbox: BBox, orientation: Orientation,
                        *, avg_char_px: int = 16) -> int:
    """Estimate how many target characters fit in ``bbox`` (soft hint)."""
    if orientation is Orientation.VERTICAL:
        cols = max(1, int(bbox.width) // avg_char_px)
        per_col = max(1, int(bbox.height) // avg_char_px)
        return cols * per_col
    rows = max(1, int(bbox.height) // avg_char_px)
    per_row = max(1, int(bbox.width) // avg_char_px)
    return rows * per_row


class TypesetEngine:
    """Renders translated regions onto a restored page image."""

    def __init__(self, resolver: FontResolver | None = None) -> None:
        self._resolver = resolver or FontResolver()

    def render_page(self, restored: Image, source: Image,
                    regions: list[TranslatedRegion]) -> Image:
        """Return ``restored`` with every region's translation typeset in.

        Args:
            restored: The inpainted page (text already cleared).
            source: The original page, used for per-region style analysis.
            regions: Translated regions to render (SFX-skipped/empty text
                regions are ignored).
        """
        from PIL import ImageDraw

        canvas = restored.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for tr in regions:
            text = tr.translation.text.strip()
            if not text:
                continue
            bbox = tr.region.bbox
            # The translated text is the target language (English / Simplified
            # Chinese), which is set horizontally — independent of the source
            # bubble's (often vertical) orientation.
            layout_orientation = _target_orientation(tr.target_lang)
            style = self._analyze(source, bbox, tr.region.orientation)
            layout = layout_text(text, bbox, layout_orientation, self._resolver)
            self._draw_layout(draw, layout, bbox, style)
        return canvas

    def _analyze(self, source: Image, bbox: BBox,
                 orientation: Orientation) -> StyleProfile:
        left, top, right, bottom = bbox.to_int_tuple()
        crop = source.convert("RGB").crop(
            (left, top, max(right, left + 1), max(bottom, top + 1)))
        return analyze_region(crop, orientation)

    def _draw_layout(self, draw, layout: LayoutResult, bbox: BBox,
                     style: StyleProfile) -> None:
        font = self._resolver.get(layout.font_size)
        stroke_width = 2 if style.has_outline else 0
        stroke_fill = style.outline_color
        if layout.orientation is Orientation.VERTICAL:
            self._draw_vertical(draw, layout, bbox, font, style, stroke_width,
                                stroke_fill)
        else:
            self._draw_horizontal(draw, layout, bbox, font, style, stroke_width,
                                  stroke_fill)

    def _draw_horizontal(self, draw, layout: LayoutResult, bbox: BBox, font,
                         style: StyleProfile, stroke_width: int, stroke_fill
                         ) -> None:
        line_h = layout.font_size + layout.line_spacing
        total_h = line_h * len(layout.lines)
        y = bbox.y + max(0, (bbox.height - total_h) / 2)
        for line in layout.lines:
            text_w = font.getbbox(line)[2]
            x = bbox.x + max(0, (bbox.width - text_w) / 2)
            draw.text((x, y), line, font=font, fill=style.text_color,
                      stroke_width=stroke_width, stroke_fill=stroke_fill)
            y += line_h

    def _draw_vertical(self, draw, layout: LayoutResult, bbox: BBox, font,
                       style: StyleProfile, stroke_width: int, stroke_fill
                       ) -> None:
        col_w = layout.font_size + layout.line_spacing
        # Columns are laid out right-to-left.
        x = bbox.x2 - col_w
        for column in layout.lines:
            y = bbox.y + 2
            for char in column:
                draw.text((x, y), char, font=font, fill=style.text_color,
                          stroke_width=stroke_width, stroke_fill=stroke_fill)
                y += col_w
            x -= col_w
            if x < bbox.x:
                break
