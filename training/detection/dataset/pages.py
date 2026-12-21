"""Cut Manga109 two-page spreads into single pages.

The app is given single pages, while Manga109 images are mostly spreads
(1654x1170). A spread is cut at its middle into the right page (``"R"``,
read first in Japanese) and the left page (``"L"``). An image taller than it
is wide is kept whole (``"F"``).

A box crossing the cut goes to each side that holds at least
``min_keep_fraction`` of its area. The sliver on a side below that fraction
becomes an *ignore* region, so the model is not told that text pixels there
are background.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .manga109 import Box, SpreadAnnotation, TextBox

MIN_KEEP_FRACTION = 0.3


@dataclass(frozen=True, slots=True)
class PageCut:
    """One page of a spread: its x-range in the spread and its labels.

    Box coordinates are relative to the page (``x`` shifted by ``x_offset``).
    """

    side: str
    x_offset: int
    width: int
    height: int
    texts: list[TextBox] = field(default_factory=list)
    ignore: list[Box] = field(default_factory=list)


def _clip(box: Box, x_start: int, x_end: int) -> Box | None:
    x0, x1 = max(box.x0, x_start), min(box.x1, x_end)
    if x1 <= x0:
        return None
    return Box(x0 - x_start, box.y0, x1 - x_start, box.y1)


def cut_spread(spread: SpreadAnnotation, *,
               min_keep_fraction: float = MIN_KEEP_FRACTION) -> list[PageCut]:
    """Return the page(s) of ``spread`` in reading order (right page first)."""
    if spread.width <= spread.height:
        return [PageCut("F", 0, spread.width, spread.height, list(spread.texts))]
    middle = spread.width // 2
    ranges = [("R", middle, spread.width), ("L", 0, middle)]
    pages = []
    for side, start, end in ranges:
        texts: list[TextBox] = []
        ignore: list[Box] = []
        for text in spread.texts:
            clipped = _clip(text.box, start, end)
            if clipped is None:
                continue
            if clipped.area >= min_keep_fraction * text.box.area:
                texts.append(TextBox(clipped, text.text))
            else:
                ignore.append(clipped)
        pages.append(PageCut(side, start, end - start, spread.height, texts, ignore))
    return pages
