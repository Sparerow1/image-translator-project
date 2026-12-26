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
from .layout import FontResolver, LayoutResult, ink_span, layout_text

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


_LANGUAGE_NAMES = {"en": "English", "zh": "Chinese"}

# Halo width relative to the font size (about 1px per 12px of text).
HALO_PER_PX = 1 / 12


def halo_width(font_size: int) -> int:
    """Outline (halo) width in px for text drawn at ``font_size``."""
    return max(1, round(font_size * HALO_PER_PX))


class TypesetEngine:
    """Renders translated regions onto a restored page image.

    Args:
        resolver: Use this font resolver for every language (tests). When
            None, each target language gets its own resolver, which finds a
            font that covers it (see :mod:`.fonts`).
    """

    def __init__(self, resolver: FontResolver | None = None) -> None:
        self._fixed_resolver = resolver
        self._resolvers: dict[str, FontResolver] = {}

    def resolver_for(self, target_lang: str) -> FontResolver:
        """The font resolver used for ``target_lang`` text (created once)."""
        if self._fixed_resolver is not None:
            return self._fixed_resolver
        if target_lang not in self._resolvers:
            self._resolvers[target_lang] = FontResolver(target_lang=target_lang)
        return self._resolvers[target_lang]

    def missing_font_notice(self, target_lang: str) -> str | None:
        """A user-facing message if no font can draw ``target_lang``, else None."""
        if self.resolver_for(target_lang).covers_target():
            return None
        language = _LANGUAGE_NAMES.get(target_lang, target_lang)
        return (f"No installed font can display {language} text, so it "
                "will show as boxes. Install a CJK font (e.g. Noto Sans CJK SC) "
                "or put one in image_translator/resources/fonts/.")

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
        background = canvas.copy()
        draw = ImageDraw.Draw(canvas)
        for tr in regions:
            text = tr.translation.text.strip()
            if not text:
                continue
            bbox = tr.region.bbox
            resolver = self.resolver_for(tr.target_lang)
            # The translated text is the target language (English / Simplified
            # Chinese), which is set horizontally — independent of the source
            # bubble's (often vertical) orientation.
            layout_orientation = _target_orientation(tr.target_lang)
            style = self._analyze(source, background, bbox, tr.region.orientation)
            layout = layout_text(text, bbox, layout_orientation, resolver)
            self._draw_layout(draw, layout, bbox, style, resolver)
        return canvas

    @staticmethod
    def _analyze(source: Image, background: Image, bbox: BBox,
                 orientation: Orientation) -> StyleProfile:
        left, top, right, bottom = bbox.to_int_tuple()
        box = (left, top, max(right, left + 1), max(bottom, top + 1))
        return analyze_region(source.convert("RGB").crop(box), orientation,
                              background=background.crop(box))

    def _draw_layout(self, draw, layout: LayoutResult, bbox: BBox,
                     style: StyleProfile, resolver: FontResolver) -> None:
        font = resolver.get(layout.font_size)
        # The halo contrasts with the text (style.outline_color); without one
        # the glyphs are drawn at their natural weight.
        stroke_width = halo_width(layout.font_size) if style.has_outline else 0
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
        # Center the ink itself: fonts leave a different gap above their letters.
        top, bottom = ink_span(layout.lines, font, layout.line_step)
        y = bbox.y + max(0, (bbox.height - (bottom - top)) / 2) - top
        for line in layout.lines:
            left, _, right, _ = font.getbbox(line)
            x = bbox.x + max(0, (bbox.width - (right - left)) / 2) - left
            draw.text((x, y), line, font=font, fill=style.text_color,
                      stroke_width=stroke_width, stroke_fill=stroke_fill)
            y += layout.line_step

    def _draw_vertical(self, draw, layout: LayoutResult, bbox: BBox, font,
                       style: StyleProfile, stroke_width: int, stroke_fill
                       ) -> None:
        col_w = layout.line_step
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
