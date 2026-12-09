"""Text layout: fit a translated string into a bubble region.

Horizontal: greedy word/character wrap + binary search on font size.
Vertical (CJK): top-to-bottom columns laid out right-to-left.

Font resolution prefers a bundled/configured TrueType font (so size scales);
falls back to Pillow's scalable default when none is available.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from ..config import RESOURCES_DIR
from ..models.enums import Orientation
from ..models.geometry import BBox

logger = logging.getLogger(__name__)

FONTS_DIR = RESOURCES_DIR / "fonts"
DEFAULT_SIZE_RANGE = (8, 48)
MIN_MARGIN_PX = 4

FontType = ImageFont.FreeTypeFont | ImageFont.ImageFont


class FontResolver:
    """Resolves a renderable font at a requested pixel size."""

    def __init__(self, font_path: Path | None = None) -> None:
        self._font_path = font_path or _find_bundled_font()
        self._cache: dict[int, FontType] = {}

    def get(self, size: int) -> FontType:
        """Return a font at ``size`` px, cached."""
        size = max(1, int(size))
        if size not in self._cache:
            self._cache[size] = self._load(size)
        return self._cache[size]

    def _load(self, size: int) -> FontType:
        if self._font_path is not None:
            try:
                return ImageFont.truetype(str(self._font_path), size)
            except OSError:
                logger.debug("Failed to load font %s; using default", self._font_path)
        try:
            return ImageFont.load_default(size=size)  # Pillow >= 10.1 scales
        except TypeError:  # pragma: no cover - very old Pillow
            return ImageFont.load_default()


def _find_bundled_font() -> Path | None:
    if FONTS_DIR.exists():
        for candidate in sorted(FONTS_DIR.glob("*.ttf")) + sorted(FONTS_DIR.glob("*.otf")):
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class LayoutResult:
    """A computed text layout ready to render."""

    lines: tuple[str, ...]
    font_size: int
    orientation: Orientation
    line_spacing: int


def _measure(font: FontType, text: str) -> tuple[int, int]:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _wrap_horizontal(text: str, font: FontType, max_width: int) -> list[str]:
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
    (minus margins), clamped to ``size_range``.
    """
    if orientation is Orientation.VERTICAL:
        return _layout_vertical(text, bbox, resolver, size_range, min_margin)
    return _layout_horizontal(text, bbox, resolver, size_range, min_margin)


def _layout_horizontal(text: str, bbox: BBox, resolver: FontResolver,
                       size_range: tuple[int, int], min_margin: int) -> LayoutResult:
    avail_w = max(1, int(bbox.width) - 2 * min_margin)
    avail_h = max(1, int(bbox.height) - 2 * min_margin)
    lo, hi = size_range
    best_size = lo
    best_lines: list[str] = [text]
    while lo <= hi:
        mid = (lo + hi) // 2
        font = resolver.get(mid)
        lines = _wrap_horizontal(text, font, avail_w)
        line_h = _measure(font, "Ag")[1] or mid
        total_h = line_h * len(lines)
        widest = max((_measure(font, line)[0] for line in lines), default=0)
        if total_h <= avail_h and widest <= avail_w:
            best_size, best_lines = mid, lines
            lo = mid + 1
        else:
            hi = mid - 1
    spacing = max(1, int(best_size * 0.2))
    return LayoutResult(tuple(best_lines), best_size, Orientation.HORIZONTAL, spacing)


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
