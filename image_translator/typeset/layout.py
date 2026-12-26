"""Text layout: fit a translated string into a bubble region.

Horizontal: greedy word/character wrap + binary search on font size.
Vertical (CJK): top-to-bottom columns laid out right-to-left.

Font resolution is per target language (see :mod:`.fonts`): a bundled or
installed font that covers the language, else Pillow's scalable default
(Latin only).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from ..models.enums import Orientation
from ..models.geometry import BBox
from .fonts import FONTS_DIR, REQUIRED_SAMPLES, FontChoice, find_font, font_covers, load_font

logger = logging.getLogger(__name__)

__all__ = ["DEFAULT_SIZE_RANGE", "FONTS_DIR", "MIN_MARGIN_PX", "FontResolver",
           "LayoutResult", "ink_span", "layout_text", "normalize_text"]

DEFAULT_SIZE_RANGE = (8, 48)
MIN_MARGIN_PX = 4

FontType = ImageFont.FreeTypeFont | ImageFont.ImageFont


class FontResolver:
    """Resolves a renderable font at a requested pixel size.

    Args:
        font_path: Use this font file; when None, look one up for
            ``target_lang`` with :func:`.fonts.find_font`.
        target_lang: Target language code ("en" or "zh") the font must cover.
        index: Face index when ``font_path`` is a collection (``.ttc``).
        search_dirs: Installed-font folders to search (None: system folders).
    """

    def __init__(self, font_path: Path | None = None, *, target_lang: str = "en",
                 index: int = 0, search_dirs: tuple[Path, ...] | None = None) -> None:
        self.target_lang = target_lang
        if font_path is not None:
            self.choice: FontChoice | None = FontChoice(Path(font_path), index)
        else:
            self.choice = find_font(target_lang, search_dirs=search_dirs)
        self._cache: dict[int, FontType] = {}

    def get(self, size: int) -> FontType:
        """Return a font at ``size`` px, cached."""
        size = max(1, int(size))
        if size not in self._cache:
            self._cache[size] = self._load(size)
        return self._cache[size]

    def covers_target(self) -> bool:
        """True if the resolved font can draw the target language legibly."""
        sample = REQUIRED_SAMPLES.get(self.target_lang, REQUIRED_SAMPLES["en"])
        return font_covers(self.get(24), sample)

    def _load(self, size: int) -> FontType:
        if self.choice is not None:
            try:
                return load_font(self.choice, size)
            except OSError:
                logger.debug("Failed to load font %s; using default", self.choice.path)
        try:
            return ImageFont.load_default(size=size)  # Pillow >= 10.1 scales
        except TypeError:  # pragma: no cover - very old Pillow
            return ImageFont.load_default()


@dataclass(frozen=True, slots=True)
class LayoutResult:
    """A computed text layout ready to render."""

    lines: tuple[str, ...]
    font_size: int
    orientation: Orientation
    line_spacing: int

    @property
    def line_step(self) -> int:
        """Pixels from one line (or column) to the next."""
        return self.font_size + self.line_spacing


# Unicode spaces a model may emit (no-break, en/em, ideographic) are laid out
# as plain spaces; zero-width characters are dropped. Many fonts lack glyphs
# for them and would draw boxes.
_SPACE_MAP = {ord(c): " " for c in "\t\u00a0\u2000\u2001\u2002\u2003\u2004"
              "\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"}
_SPACE_MAP.update({ord(c): None for c in "\u200b\u200c\u200d\u2060\ufeff"})


def normalize_text(text: str) -> str:
    """Tidy translated text for layout.

    Unicode spaces become plain spaces and zero-width characters are removed;
    runs of spaces collapse to one. Line breaks (``\\n``) are kept as
    explicit breaks; blank lines are dropped.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_SPACE_MAP)
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def _measure(font: FontType, text: str) -> tuple[int, int]:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _line_spacing(size: int) -> int:
    return max(1, int(size * 0.2))


def ink_span(lines: Sequence[str], font: FontType, line_step: int) -> tuple[int, int]:
    """Top and bottom of the drawn ink, relative to where the first line is drawn.

    Uses the same line step as the renderer, so a layout that fits by this
    measure also fits when drawn.
    """
    spans = [(i * line_step + box[1], i * line_step + box[3])
             for i, box in enumerate(font.getbbox(line) for line in lines)]
    return min(top for top, _ in spans), max(bottom for _, bottom in spans)


def _wrap_horizontal(text: str, font: FontType, max_width: int) -> list[str]:
    """Wrap each ``\\n``-separated line of ``text`` to ``max_width``."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        lines += _wrap_paragraph(paragraph, font, max_width)
    return lines or [""]


def _wrap_paragraph(text: str, font: FontType, max_width: int) -> list[str]:
    """Greedy wrap by words, falling back to character wrap for CJK/long tokens."""
    words = text.split(" ") if " " in text else list(text)
    sep = " " if " " in text else ""
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current}{sep}{word}" if current else word
        if _measure(font, trial)[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def layout_text(text: str, bbox: BBox, orientation: Orientation,
                resolver: FontResolver, *,
                size_range: tuple[int, int] = DEFAULT_SIZE_RANGE,
                min_margin: int = MIN_MARGIN_PX) -> LayoutResult:
    """Fit ``text`` into ``bbox`` by binary-searching the largest font size.

    Returns the largest size at which the wrapped text fits within the box
    (minus margins), clamped to ``size_range``. The text is tidied first
    (:func:`normalize_text`); a ``\\n`` in it starts a new line.
    """
    text = normalize_text(text)
    if orientation is Orientation.VERTICAL:
        return _layout_vertical(text, bbox, resolver, size_range, min_margin)
    return _layout_horizontal(text, bbox, resolver, size_range, min_margin)


def _layout_horizontal(text: str, bbox: BBox, resolver: FontResolver,
                       size_range: tuple[int, int], min_margin: int) -> LayoutResult:
    avail_w = max(1, int(bbox.width) - 2 * min_margin)
    avail_h = max(1, int(bbox.height) - 2 * min_margin)
    lo, hi = size_range
    best_size = lo
    # Used as is when even the smallest size is too big for the box.
    best_lines = _wrap_horizontal(text, resolver.get(lo), avail_w)
    while lo <= hi:
        mid = (lo + hi) // 2
        font = resolver.get(mid)
        lines = _wrap_horizontal(text, font, avail_w)
        top, bottom = ink_span(lines, font, mid + _line_spacing(mid))
        total_h = bottom - top
        widest = max((_measure(font, line)[0] for line in lines), default=0)
        if total_h <= avail_h and widest <= avail_w:
            best_size, best_lines = mid, lines
            lo = mid + 1
        else:
            hi = mid - 1
    return LayoutResult(tuple(best_lines), best_size, Orientation.HORIZONTAL,
                        _line_spacing(best_size))


def _layout_vertical(text: str, bbox: BBox, resolver: FontResolver,
                     size_range: tuple[int, int], min_margin: int) -> LayoutResult:
    """Lay out CJK text in vertical columns (right-to-left)."""
    avail_w = max(1, int(bbox.width) - 2 * min_margin)
    avail_h = max(1, int(bbox.height) - 2 * min_margin)
    chars = [c for c in text if not c.isspace()]
    lo, hi = size_range
    best_size = lo
    best_cols: list[str] = ["".join(chars)]
    while lo <= hi:
        mid = (lo + hi) // 2
        chars_per_col = max(1, avail_h // mid)
        columns = [chars[i:i + chars_per_col] for i in range(0, len(chars), chars_per_col)]
        columns = columns or [[]]
        total_w = len(columns) * mid
        if total_w <= avail_w:
            best_size = mid
            best_cols = ["".join(col) for col in columns]
            lo = mid + 1
        else:
            hi = mid - 1
    spacing = max(1, int(best_size * 0.1))
    return LayoutResult(tuple(best_cols), best_size, Orientation.VERTICAL, spacing)
