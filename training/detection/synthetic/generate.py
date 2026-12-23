"""Synthetic training pages: real Manga109 pages plus drawn-on text (D10).

Auto masks can't label text over art or screentone (those boxes are
*ignore*). Synthetic text fills that gap: we draw Japanese text onto empty
areas of real exported pages, so the mask is known exactly, including on
busy art.

Each synthetic page starts from an exported page (keeping its real boxes
and mask) and adds a few text blocks where the page has no labels. A block
is one or more columns (or rows) of text with a random font, size and
style:

- ``plain``: black letters; sometimes inside a drawn white bubble;
- ``outlined``: black letters with a white outline (common on art);
- ``inverted``: white letters with a black outline;
- ``hollow``: paper-coloured letters with a thin black outline;
- ``screentone`` / ``crosshatch``: thin black outline, letters filled with
  a dot or line pattern (det-v3; off by default);
- ``panel``: white letters on a black panel; only the letters are text
  (det-v3; off by default);
- ``double_rim`` / ``split`` / ``gradient`` / ``shadow``: title letters with
  several borders or tones (det-v4, :mod:`.title_styles`; only large
  lettering uses them by default).

The mask marks everything the text drew (letters and their outline), not
the bubble. Text comes from the transcriptions of the same split, so there
is no leakage from val/test books.

Options aimed at text the detector misses (D10, det-v2):

- ``font_style_weights`` picks fonts by style (e.g. more handwriting);
- ``big_text_prob`` makes some blocks short titles in large letters;
- page hints (:mod:`training.detection.train.hints`) mark the base page's unlabelled text as
  occupied, so drawn text never lands on it.

Options for det-v3 (all off by default, so older runs reproduce):

- the three extra styles above, through ``style_weights``;
- ``shout_prob``: large slanted shouts ending in ``!!``/``!?``/``ー``,
  mostly in handwriting fonts, sometimes with a loose mark (``!!``, ``♡``)
  drawn a little apart but inside the block's box;
- ``title_prob``: one heading line in heavy or decorated fonts, often with
  furigana above it and sometimes in a drawn frame.

Options for det-v4 (off by default as well). The random spots above rarely
fit big letters (about a third of the blocks over 130 px were placed), so
these two are placed first, anywhere they fit, and shrink until they do:

- ``lettering_prob`` (per page): one block of large letters, 1-4 lines set
  close together, like chapter titles and brush lettering;
- ``side_text_prob`` (per page): one tall column along the left or right page
  edge: a title in large letters or a long line of small editorial text,
  on the art or on a white, grey or black strip;
- ``note_prob`` (per page): a few pen-written notes
  (:mod:`~training.detection.synthetic.handwriting`): paragraphs like diary
  pages and author comments, and short tilted asides with arrows and hearts.
"""

from __future__ import annotations

import io
import logging
import os
import random
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from ..dataset.automask import BACKGROUND, TEXT
from ..dataset.ends import without_unlabelled_ends
from ..dataset.export import PageRecord, read_gray, read_labels, write_image
from ..dataset.manga109 import Box
from ..train.hints import PageHint
from .fonts import font_style
from .handwriting import render_note
from .paper import blank_page
from .title_styles import MIN_TITLE_PX, TITLE_STYLES, TitleLook, cast_shadow, choose_look, ramp

logger = logging.getLogger(__name__)

STYLES = ("plain", "outlined", "inverted", "hollow", "screentone", "crosshatch", "panel",
          *TITLE_STYLES)
PATTERN_STYLES = ("screentone", "crosshatch")
MIN_PATTERN_PX = 32
"""Smaller letters can't show a fill pattern; they are drawn ``hollow``."""
MIN_SIDE_ASPECT = 2
"""Side text is at least this many times as tall as it is wide."""
SHOUT_ENDINGS = ("!!", "!?", "!", "ー!!", "っ!!", "!!!", "ー")
LOOSE_MARKS = ("!!", "!?", "!", "♡", "～", "!!!", "?")
_HIRAGANA = "".join(chr(c) for c in range(0x3042, 0x3094))


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    """Tunables for :func:`make_synthetic_page`."""

    blocks: tuple[int, int] = (2, 6)
    """Min/max text blocks added per page."""
    font_px: tuple[int, int] = (14, 64)
    chars_per_line: tuple[int, int] = (3, 10)
    lines: tuple[int, int] = (1, 5)
    vertical_prob: float = 0.8
    style_weights: tuple[float, ...] = (0.35, 0.35, 0.15, 0.15)
    """Weights for the first ``len(style_weights)`` of :data:`STYLES` (the
    others are never drawn)."""
    bubble_prob: float = 0.4
    """Chance a ``plain`` block gets a drawn white bubble behind it."""
    furigana_prob: float = 0.25
    rotation_deg: float = 8.0
    rotation_prob: float = 0.3
    blur_prob: float = 0.4
    jpeg_quality: tuple[int, int] = (70, 95)
    placement_tries: int = 40
    margin_px: int = 6
    min_contrast: float = 80.0
    """Minimum gap between a block's outer colour and the background under it."""
    font_style_weights: tuple[tuple[str, float], ...] = ()
    """``(style, weight)`` pairs for picking fonts by :func:`~.fonts.font_style`;
    styles not listed weigh 1. Empty: every font equally likely."""
    big_text_prob: float = 0.0
    """Chance a block is a short title in large letters."""
    big_font_px: tuple[int, int] = (72, 160)
    big_chars: tuple[int, int] = (2, 6)
    """Characters in a big-text block (one line)."""
    shout_prob: float = 0.0
    """Chance a block is a shout (checked before titles and big text)."""
    shout_font_px: tuple[int, int] = (56, 140)
    shout_chars: tuple[int, int] = (2, 5)
    """Characters of text in a shout, before its ending."""
    shout_rotation_deg: float = 20.0
    shout_font_weights: tuple[tuple[str, float], ...] = (("handwriting", 4.0), ("display", 2.0))
    shout_mark_prob: float = 0.4
    """Chance a shout gets a loose mark beside it."""
    title_prob: float = 0.0
    """Chance a block is a title line."""
    title_font_px: tuple[int, int] = (36, 96)
    title_chars: tuple[int, int] = (2, 8)
    title_vertical_prob: float = 0.3
    title_font_weights: tuple[tuple[str, float], ...] = (
        ("decorated", 3.0), ("display", 3.0), ("mincho", 2.0), ("gothic", 2.0))
    title_furigana_prob: float = 0.5
    title_frame_prob: float = 0.4
    lettering_prob: float = 0.0
    """Chance a page gets one block of large lettering."""
    lettering_font_px: tuple[int, int] = (72, 220)
    lettering_lines: tuple[int, int] = (1, 4)
    lettering_chars: tuple[int, int] = (2, 7)
    """Characters per line of lettering."""
    lettering_line_spacing: tuple[float, float] = (1.0, 1.3)
    lettering_vertical_prob: float = 0.6
    lettering_style_weights: tuple[float, ...] = (0.35, 0.3, 0.1, 0.05, 0.05, 0.03, 0.12,
                                                  0.12, 0.09, 0.09, 0.1)
    """Letter style weights (see :data:`STYLES`) for lettering."""
    lettering_font_weights: tuple[tuple[str, float], ...] = (
        ("display", 3.0), ("handwriting", 2.5), ("mincho", 2.0), ("rounded", 1.5),
        ("decorated", 1.0), ("gothic", 0.5))
    side_text_prob: float = 0.0
    """Chance a page gets one column of text along its left or right edge."""
    side_title_prob: float = 0.5
    """Chance side text is a title in large letters rather than small editorial text."""
    side_title_font_px: tuple[int, int] = (48, 120)
    side_editorial_font_px: tuple[int, int] = (18, 30)
    """Smaller letters in thin fonts are mostly too faint for the mask to mark."""
    side_height: tuple[float, float] = (0.3, 0.92)
    """Height of side text as a share of the page height."""
    side_edge_gap: tuple[float, float] = (0.0, 0.03)
    """Gap between side text and the page edge, as a share of the page width."""
    side_strip_prob: float = 0.6
    """Chance side text sits on a drawn strip instead of the page itself."""
    side_strip_weights: tuple[float, ...] = ()
    """Weights of white, grey and black strips; empty: equally likely."""
    note_prob: float = 0.0
    """Chance a page gets pen-written notes."""
    notes: tuple[int, int] = (1, 4)
    """Notes on such a page."""
    note_font_px: tuple[int, int] = (15, 32)
    note_paragraph_prob: float = 0.4
    """Chance a note is a paragraph rather than a short aside."""
    note_paragraph_lines: tuple[int, int] = (3, 9)
    note_paragraph_chars: tuple[int, int] = (7, 20)
    note_aside_lines: tuple[int, int] = (1, 3)
    note_aside_chars: tuple[int, int] = (2, 8)
    note_vertical_prob: float = 0.5
    note_box_prob: float = 0.25
    """Chance a paragraph sits in a drawn white box."""
    note_arrow_prob: float = 0.4
    """Chance an aside has an arrow."""
    note_heart_prob: float = 0.15
    note_rotation_deg: float = 15.0
    """Largest tilt of an aside (paragraphs tilt at most 3 degrees)."""
    note_max_busy: float = 0.08
    """Most drawn lines under a note, as a share of its area: people write where
    it can be read."""
    paragraph_prob: float = 0.0
    """Chance a page gets printed paragraphs."""
    paragraphs: tuple[int, int] = (1, 3)
    """Paragraphs on such a page."""
    paragraph_font_px: tuple[int, int] = (15, 30)
    paragraph_lines: tuple[int, int] = (2, 14)
    paragraph_chars: tuple[int, int] = (7, 26)
    paragraph_line_spacing: tuple[float, float] = (1.15, 1.8)
    paragraph_vertical_prob: float = 0.25
    paragraph_box_prob: float = 0.35
    """Chance a paragraph sits on a drawn white, grey or black box."""
    blank_page_prob: float = 0.0
    """Chance a page is plain paper holding only paragraphs or long notes."""
    blank_note_prob: float = 0.4
    """Chance such a page holds notes rather than print."""
    fit_tries: int = 8
    """Attempts to fit lettering or side text (smaller, or in another style)."""
    spot_tries: int = 6
    """Spots tried for each attempt before the block changes style."""
    min_visible_share: float = 0.95
    """Least share of lettering, side text or a note that must stand out from
    the art under it."""
    min_letter_visible: float = 0.75
    """The same for every letter-sized part of it, so no single letter vanishes."""


@dataclass(frozen=True, slots=True)
class RenderedBlock:
    """One drawn text block, before it is placed on a page.

    ``fill`` and ``stroke`` are coverage maps (0..1) of the letters and of
    letters plus outline. ``text`` is what was drawn.
    """

    fill: np.ndarray
    stroke: np.ndarray
    fill_value: int
    stroke_value: int
    text: str
    pattern: np.ndarray | None = None
    """For pattern styles: where (0..1) the letters' inside is drawn dark."""
    inner: np.ndarray | None = None
    """For title styles: coverage (0..1) of the letters plus their inner rim."""
    inner_value: int = 0
    tones: np.ndarray | None = None
    """For title styles: the letters' grey per pixel, instead of ``fill_value``."""


@lru_cache(maxsize=64)
def font_charset(font_path: Path) -> frozenset[str]:
    """Return the characters ``font_path`` can draw."""
    with TTFont(str(font_path), fontNumber=0, lazy=True) as font:
        return frozenset(chr(code) for code in font.getBestCmap())


def usable_text(text: str, charset: frozenset[str]) -> str:
    """Drop whitespace and characters the font can't draw."""
    return "".join(ch for ch in text if not ch.isspace() and ch in charset)


def wrap(text: str, per_line: int, max_lines: int) -> list[str]:
    """Cut ``text`` into at most ``max_lines`` chunks of ``per_line`` characters."""
    lines = [text[i:i + per_line] for i in range(0, len(text), per_line)]
    return lines[:max_lines]


def _draw_layer(size: tuple[int, int], placements: list[tuple[tuple[float, float], str,
                ImageFont.FreeTypeFont]], direction: str, stroke_px: int) -> np.ndarray:
    layer = Image.new("L", size, 0)
    draw = ImageDraw.Draw(layer)
    for xy, text, font in placements:
        draw.text(xy, text, font=font, fill=255, direction=direction,
                  stroke_width=stroke_px, stroke_fill=255)
    return np.asarray(layer, dtype=np.float32) / 255.0


def render_block(lines: list[str], font_path: Path, font_px: int, *, vertical: bool,
                 style: str, rng: random.Random, furigana_prob: float = 0.0,
                 rotation: float = 0.0, mark: str = "", mark_gap: float = 0.0,
                 furigana_above: bool = False,
                 line_spacing: tuple[float, float] = (1.25, 1.6),
                 solid: bool = False, dark_outside: bool | None = None) -> RenderedBlock:
    """Draw ``lines`` as one text block and return its coverage maps.

    Vertical blocks run top to bottom, columns right to left (Japanese
    order). Furigana, when added, is a short column of small kana to the
    right of a main column, or with ``furigana_above`` a short row above a
    horizontal line.

    Args:
        mark: A loose mark (e.g. ``"!!"``) drawn after the text, one more
            column to the left (vertical) or after the first line
            (horizontal), ``mark_gap`` font sizes further away. It is part of
            the block and its text.
        line_spacing: Range of the distance between lines, in font sizes.
        solid: Count the letters as part of the outline layer everywhere. The
            outline of glyphs whose contour crosses itself has holes, which
            would stay unlabelled in the mask. Off by default, as it changes the
            pages of older settings.
        dark_outside: For title styles, whether the outer border is black
            rather than white (default: random).

    Raises:
        ValueError: for an unknown style or when nothing was drawn.
    """
    if style not in STYLES:
        raise ValueError(f"Unknown style: {style}")
    font = ImageFont.truetype(str(font_path), font_px)
    charset = font_charset(font_path)
    small_px = max(8, font_px * 45 // 100)
    small = ImageFont.truetype(str(font_path), small_px)
    if style in ("plain", "panel"):
        stroke_px = 0
    else:
        stroke_px = max(1, round(font_px * rng.uniform(0.06, 0.16)))
    if style in ("hollow", *PATTERN_STYLES):
        stroke_px = max(1, round(font_px * 0.05))
    look = None
    if style in TITLE_STYLES:
        look = choose_look(style, font_px, rng, dark_outside)
        stroke_px = look.reach_px
    step = round(font_px * rng.uniform(*line_spacing))
    longest = max(len(line) for line in lines)
    pad = stroke_px + small_px + 4
    gap = round(font_px * mark_gap)
    if vertical:
        columns = len(lines) + (1 if mark else 0)
        size = (step * columns + gap + small_px + 2 * pad,
                round(font_px * 1.1 * max(longest, len(mark))) + 2 * pad)
    else:
        first = round(font_px * 1.1 * len(lines[0])) + (gap + round(font_px * 1.1 * len(mark))
                                                       if mark else 0)
        size = (max(round(font_px * 1.1 * longest), first) + 2 * pad,
                step * len(lines) + 2 * pad)
    placements = []
    drawn = []
    for i, line in enumerate(lines):
        if vertical:
            x = size[0] - pad - small_px - step * (i + 1) + (step - font_px) / 2
            placements.append(((x, pad), line, font))
            if rng.random() < furigana_prob:
                kana = usable_text("".join(rng.choice(_HIRAGANA) for _ in range(4)), charset)
                if kana:
                    placements.append(((x + font_px + 1, pad + font_px * 0.3),
                                       kana[:rng.randint(1, 4)], small))
        else:
            placements.append(((pad, pad + step * i), line, font))
            if furigana_above and rng.random() < furigana_prob:
                kana = usable_text("".join(rng.choice(_HIRAGANA) for _ in range(6)), charset)
                if kana:
                    placements.append(((pad + font_px * 0.2, pad + step * i - small_px - 1),
                                       kana[:rng.randint(2, 6)], small))
        drawn.append(line)
    if mark:
        if vertical:
            x = size[0] - pad - small_px - step * (len(lines) + 1) - gap + (step - font_px) / 2
            placements.append(((x, pad), mark, font))
        else:
            placements.append(((pad + round(font_px * 1.1 * len(lines[0])) + gap, pad),
                               mark, font))
        drawn.append(mark)
    direction = "ttb" if vertical else "ltr"
    if look is not None:
        return _title_block(size, placements, direction, look, (step - font_px) / 2,
                            rotation, "".join(drawn), rng)
    fill = _draw_layer(size, placements, direction, 0)
    stroke = _draw_layer(size, placements, direction, stroke_px) if stroke_px else fill.copy()
    if solid:
        stroke = np.maximum(stroke, fill)
    if rotation:
        fill, stroke = (_rotate(layer, rotation) for layer in (fill, stroke))
    ys, xs = np.nonzero(stroke > 0.02)
    if ys.size == 0:
        raise ValueError("Nothing was drawn (font lacks every character?)")
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    # The first four styles' values are always drawn (in this order) so the
    # det-v1/det-v2 settings keep making the same pages.
    values = {
        "plain": (0, 0),
        "outlined": (rng.randint(0, 30), 255),
        "inverted": (255, rng.randint(0, 30)),
        "hollow": (255, rng.randint(0, 40)),
    }
    if style == "panel":
        fill_value = stroke_value = rng.randint(225, 255)
    elif style in PATTERN_STYLES:
        fill_value, stroke_value = 255, rng.randint(0, 40)
    else:
        fill_value, stroke_value = values[style]
    pattern = fill_pattern(style, fill[crop].shape, rng) if style in PATTERN_STYLES else None
    return RenderedBlock(fill[crop], stroke[crop], fill_value, stroke_value, "".join(drawn),
                         pattern)


def _title_block(size: tuple[int, int], placements: list[tuple[tuple[float, float], str,
                 ImageFont.FreeTypeFont]], direction: str, look: TitleLook, half_gap: float,
                 rotation: float, text: str, rng: random.Random) -> RenderedBlock:
    """Draw ``placements`` in a title style (:mod:`.title_styles`).

    The letters' two greys run from top to bottom of a horizontal line; in a
    vertical one either across the column or down its whole length.
    ``half_gap`` is half the space between two lines.

    Raises:
        ValueError: when nothing was drawn.
    """
    fill = _draw_layer(size, placements, direction, 0)
    # Each layer holds the one inside it: the outline of a glyph whose contour
    # crosses itself has holes.
    inner = np.maximum(fill, _draw_layer(size, placements, direction, look.inner_px)) \
        if look.inner_px else None
    outer = np.maximum(fill if inner is None else inner,
                       _draw_layer(size, placements, direction, look.outer_px))
    outer = cast_shadow(outer, look.shadow)
    tones = np.full(fill.shape, look.fill[0], np.float32)
    if look.fill[0] != look.fill[1]:
        down = direction == "ltr" or rng.random() < 0.5
        for (x, y), line, font in placements:
            left, top, right, bottom = font.getbbox(line, direction=direction)
            x0, x1, y0, y1 = x + left, x + right, y + top, y + bottom
            rows = slice(max(0, round(y0 - max(0.0, half_gap))), max(0, round(y1 + half_gap) + 1))
            cols = slice(max(0, round(x0 - max(0.0, half_gap))), max(0, round(x1 + half_gap) + 1))
            if down:
                greys = ramp(size[1], y0, y1, look.fill, look.sharp)[rows, None]
            else:
                greys = ramp(size[0], x0, x1, look.fill, look.sharp)[None, cols]
            tones[rows, cols] = greys
    if rotation:
        fill, outer = _rotate(fill, rotation), _rotate(outer, rotation)
        inner = None if inner is None else _rotate(inner, rotation)
        tones = _rotate(tones / 255.0, rotation) * 255.0
    ys, xs = np.nonzero(outer > 0.02)
    if ys.size == 0:
        raise ValueError("Nothing was drawn (font lacks every character?)")
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    return RenderedBlock(fill[crop], outer[crop], look.fill[0], look.outer_value, text,
                         inner=None if inner is None else inner[crop],
                         inner_value=look.inner_value, tones=tones[crop])


def fill_pattern(style: str, shape: tuple[int, int], rng: random.Random) -> np.ndarray:
    """A ``0/1`` dot (``screentone``) or line (``crosshatch``) pattern of ``shape``."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    period = rng.randint(4, 8)
    if style == "screentone":
        oy, ox = rng.randrange(period), rng.randrange(period)
        dy = (ys + oy) % period - period / 2
        dx = (xs + ox) % period - period / 2
        return (dy * dy + dx * dx <= (period * rng.uniform(0.25, 0.4)) ** 2).astype(np.float32)
    if style == "crosshatch":
        width = rng.randint(1, 2)
        lines = (xs + ys) % period < width
        if rng.random() < 0.6:
            lines |= (xs - ys) % period < width
        return lines.astype(np.float32)
    raise ValueError(f"No fill pattern for style: {style}")


def _rotate(layer: np.ndarray, degrees: float) -> np.ndarray:
    image = Image.fromarray((layer * 255).astype(np.uint8))
    rotated = image.rotate(degrees, resample=Image.BILINEAR, expand=True)
    return np.asarray(rotated, dtype=np.float32) / 255.0


def composite(gray: np.ndarray, mask: np.ndarray, block: RenderedBlock,
              x: int, y: int) -> Box:
    """Draw ``block`` onto ``gray`` at ``(x, y)`` and mark it in ``mask``.

    Returns the block's box in page coordinates.
    """
    h, w = block.stroke.shape
    region = gray[y:y + h, x:x + w].astype(np.float32)
    region = region * (1 - block.stroke) + block.stroke_value * block.stroke
    if block.inner is not None:
        region = region * (1 - block.inner) + block.inner_value * block.inner
    letters = block.fill_value if block.tones is None else block.tones
    region = region * (1 - block.fill) + letters * block.fill
    if block.pattern is not None:
        dark = block.fill * block.pattern
        region = region * (1 - dark) + block.stroke_value * dark
    gray[y:y + h, x:x + w] = np.clip(region + 0.5, 0, 255).astype(np.uint8)
    mask[y:y + h, x:x + w][block.stroke > 0.5] = TEXT
    return Box(x, y, x + w, y + h)


def is_visible(background: np.ndarray, block: RenderedBlock,
               config: SyntheticConfig) -> bool:
    """Return whether ``block`` would stand out from ``background``.

    A block's outermost colour (its outline, or its letters when it has no
    outline) must differ from the average background under it by at least
    ``min_contrast``; otherwise the mask would mark text nobody can see.
    """
    outer = block.stroke > 0.5
    if not outer.any():
        return False
    mean = float(background[outer].mean())
    return abs(mean - block.stroke_value) >= config.min_contrast


def _visible_ink(background: np.ndarray, block: RenderedBlock, blur_px: float,
                 config: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """``(ink, visible)`` bool maps: ``block``'s outermost colour, and where it stands out."""
    ink = block.stroke > 0.5
    if block.inner is not None:
        ink &= block.inner <= 0.5     # the outline is what borders the art
    elif block.stroke_value != block.fill_value or block.tones is not None:
        ink &= block.fill <= 0.5
    around = cv2.GaussianBlur(background.astype(np.float32), (0, 0), max(1.0, blur_px))
    return ink, ink & (np.abs(around - block.stroke_value) >= config.min_contrast)


def visible_share(background: np.ndarray, block: RenderedBlock, blur_px: float,
                  config: SyntheticConfig) -> float:
    """Share of ``block``'s outermost colour that stands out from the art under it.

    :func:`is_visible` compares averages, so big black letters lying half on
    black hair pass it. Here each pixel is compared with the background
    around it, blurred by ``blur_px`` so screentone dots count as grey.
    """
    ink, visible = _visible_ink(background, block, blur_px, config)
    return float(visible.sum() / ink.sum()) if ink.any() else 0.0


def is_readable(background: np.ndarray, block: RenderedBlock, font_px: int, blur_px: float,
                config: SyntheticConfig) -> bool:
    """Whether all of ``block`` stands out from the art under it, letter by letter.

    ``min_visible_share`` applies to the whole block and ``min_letter_visible``
    to every ``font_px`` square in it: in a long block one letter can vanish in
    black art while the block's own share stays high. Squares with little ink
    (under 30 % of the fullest one, e.g. the tip of a stroke) are not judged.
    """
    ink, visible = _visible_ink(background, block, blur_px, config)
    if not ink.any() or visible.sum() < config.min_visible_share * ink.sum():
        return False
    inked, seen = (cv2.boxFilter(layer.astype(np.float32), -1, (font_px, font_px),
                                 normalize=False, borderType=cv2.BORDER_CONSTANT)
                   for layer in (ink, visible))
    judged = inked >= 0.3 * inked.max()
    return bool((seen[judged] >= config.min_letter_visible * inked[judged]).all())


def draw_bubble(gray: np.ndarray, footprint: Box, rng: random.Random) -> None:
    """Draw a white speech bubble (black border) filling ``footprint``."""
    center = ((footprint.x0 + footprint.x1) // 2, (footprint.y0 + footprint.y1) // 2)
    axes = (footprint.width // 2 - 1, footprint.height // 2 - 1)
    cv2.ellipse(gray, center, axes, 0, 0, 360, 255, thickness=-1)
    cv2.ellipse(gray, center, axes, 0, 0, 360, rng.randint(0, 40),
                thickness=rng.randint(2, 4), lineType=cv2.LINE_AA)


def draw_panel(gray: np.ndarray, footprint: Box, rng: random.Random) -> None:
    """Fill ``footprint`` with a dark panel (rounded box or blob) for white letters."""
    value = rng.randint(0, 40)
    if rng.random() < 0.5:
        center = ((footprint.x0 + footprint.x1) // 2, (footprint.y0 + footprint.y1) // 2)
        axes = (footprint.width // 2 - 1, footprint.height // 2 - 1)
        cv2.ellipse(gray, center, axes, 0, 0, 360, value, thickness=-1)
        return
    radius = max(1, min(footprint.width, footprint.height) // rng.randint(4, 8))
    x0, y0, x1, y1 = footprint.x0, footprint.y0, footprint.x1 - 1, footprint.y1 - 1
    cv2.rectangle(gray, (x0 + radius, y0), (x1 - radius, y1), value, thickness=-1)
    cv2.rectangle(gray, (x0, y0 + radius), (x1, y1 - radius), value, thickness=-1)
    for cx, cy in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                   (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(gray, (cx, cy), radius, value, thickness=-1)


def draw_frame(gray: np.ndarray, footprint: Box, rng: random.Random) -> None:
    """Draw a white box with a black border filling ``footprint`` (a title frame)."""
    cv2.rectangle(gray, (footprint.x0, footprint.y0), (footprint.x1 - 1, footprint.y1 - 1),
                  255, thickness=-1)
    cv2.rectangle(gray, (footprint.x0, footprint.y0), (footprint.x1 - 1, footprint.y1 - 1),
                  rng.randint(0, 40), thickness=rng.randint(2, 4))


def find_free_spot(occupied: np.ndarray, size: tuple[int, int], rng: random.Random,
                   tries: int) -> tuple[int, int] | None:
    """Return a top-left ``(x, y)`` where a ``size=(h, w)`` box hits no occupied pixel."""
    page_h, page_w = occupied.shape
    h, w = size
    if h >= page_h or w >= page_w:
        return None
    for _ in range(tries):
        x, y = rng.randint(0, page_w - w), rng.randint(0, page_h - h)
        if not occupied[y:y + h, x:x + w].any():
            return x, y
    return None


def _window_sums(values: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every ``h`` x ``w`` window of a 0/1 map, by its top-left corner."""
    total = cv2.integral(values.astype(np.uint8))
    return total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]


def busy_map(gray: np.ndarray) -> np.ndarray:
    """Where the page has drawn lines and edges, as bool; flat tone is calm."""
    fine = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)   # merges screentone dots
    return np.abs(fine - cv2.GaussianBlur(fine, (0, 0), 10)) > 35


def find_any_free_spots(occupied: np.ndarray, size: tuple[int, int], rng: random.Random,
                        count: int, busy: np.ndarray | None = None, max_busy: float = 1.0
                        ) -> list[tuple[int, int]]:
    """Like :func:`find_free_spot`, but finds a spot whenever there is one.

    Every position is checked, and up to ``count`` of the free ones are picked
    at random (``(x, y)`` corners; empty if there are none). With a ``busy``
    map, at most ``max_busy`` of a spot may be busy.
    """
    h, w = size
    if h > occupied.shape[0] or w > occupied.shape[1]:
        return []
    fits = _window_sums(occupied, h, w) == 0
    if busy is not None:
        fits &= _window_sums(busy, h, w) <= max_busy * h * w
    free = np.flatnonzero(fits)
    picks = rng.sample(range(free.size), min(count, free.size))
    return [divmod(int(free[i]), fits.shape[1])[::-1] for i in picks]


def degrade(gray: np.ndarray, rng: random.Random, config: SyntheticConfig) -> np.ndarray:
    """Blur a little and re-encode as JPEG so drawn text looks scanned like the page."""
    if rng.random() < config.blur_prob:
        gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(0.3, 0.8))
    quality = rng.randint(*config.jpeg_quality)
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, format="JPEG", quality=quality)
    return np.asarray(Image.open(buffer).convert("L"))


def pick_font(fonts: list[Path], rng: random.Random, config: SyntheticConfig) -> Path:
    """A random font, weighted by style when ``config.font_style_weights`` is set."""
    if not config.font_style_weights:
        return rng.choice(fonts)
    return _weighted_font(fonts, rng, config.font_style_weights)


def _weighted_font(fonts: list[Path], rng: random.Random,
                   style_weights: tuple[tuple[str, float], ...]) -> Path:
    weights = dict(style_weights)
    return rng.choices(fonts, weights=[weights.get(font_style(f), 1.0) for f in fonts])[0]


def _choose_style(rng: random.Random, config: SyntheticConfig) -> str:
    return _weighted_style(rng, config.style_weights)


def _weighted_style(rng: random.Random, weights: tuple[float, ...]) -> str:
    if len(weights) > len(STYLES):
        raise ValueError(f"style_weights has {len(weights)} weights; "
                         f"there are {len(STYLES)} styles")
    return rng.choices(STYLES[:len(weights)], weights=weights)[0]


def _ending(charset: frozenset[str], choices: tuple[str, ...], rng: random.Random) -> str:
    usable = [c for c in choices if all(ch in charset for ch in c)]
    return rng.choice(usable) if usable else ""


def _long_text(corpus: list[str], charset: frozenset[str], length: int,
               rng: random.Random) -> str:
    """``length`` drawable characters joined from random corpus lines (may be fewer).

    Lines without any letter or digit (``………``) are skipped.
    """
    text = ""
    for _ in range(50):
        if len(text) >= length:
            break
        line = usable_text(rng.choice(corpus), charset)
        if any(ch.isalnum() for ch in line):
            text += line
    return text[:length]


def _other_style(style: str) -> str:
    """The style to try when ``style`` doesn't stand out: plain <-> outlined."""
    return "outlined" if style == "plain" else "plain"


def place_lettering(gray: np.ndarray, mask: np.ndarray, occupied: np.ndarray,
                    corpus: list[str], fonts: list[Path], rng: random.Random,
                    config: SyntheticConfig) -> tuple[Box, str] | None:
    """Draw one block of large lettering where it fits (det-v4).

    Where the letters don't stand out from the art (:func:`is_readable`) they
    switch between plain and outlined; title styles keep their style and switch
    between a black and a white outer border. They shrink by 15 % when they fit
    nowhere or neither style stands out, but not below ``lettering_font_px``'s
    minimum. Updates ``gray``, ``mask`` and ``occupied`` in place.

    Returns:
        The block's box and text, or ``None`` if it fits nowhere.
    """
    font_path = _weighted_font(fonts, rng, config.lettering_font_weights)
    per_line = rng.randint(*config.lettering_chars)
    count = rng.randint(*config.lettering_lines)
    text = _long_text(corpus, font_charset(font_path), per_line * count, rng)
    if not text:
        return None
    lines = wrap(text, per_line, count)
    style = _weighted_style(rng, config.lettering_style_weights)
    vertical = rng.random() < config.lettering_vertical_prob
    rotation = rng.uniform(-config.rotation_deg, config.rotation_deg) \
        if rng.random() < config.rotation_prob else 0.0
    dark_outside = rng.random() < 0.7 if style in TITLE_STYLES else None
    smallest = config.lettering_font_px[0]
    font_px = rng.randint(*config.lettering_font_px)
    unreadable = 0
    for _ in range(config.fit_tries):
        block = render_block(lines, font_path, font_px, vertical=vertical, style=style, rng=rng,
                             rotation=rotation, line_spacing=config.lettering_line_spacing,
                             solid=True, dark_outside=dark_outside)
        h, w = block.stroke.shape
        panel = style == "panel"
        pad = config.margin_px + (round(font_px * 0.4) if panel else 0)
        spots = find_any_free_spots(occupied, (h + 2 * pad, w + 2 * pad), rng, config.spot_tries)
        for left, top in spots:
            x, y = left + pad, top + pad
            if panel or is_readable(gray[y:y + h, x:x + w], block, font_px, font_px * 0.1, config):
                area = Box(left, top, x + w + pad, y + h + pad)
                occupied[area.y0:area.y1, area.x0:area.x1] = True
                if panel:   # a plain box: draw_panel's oval would cut off the corners
                    gray[area.y0:area.y1, area.x0:area.x1] = rng.randint(0, 40)
                return composite(gray, mask, block, x, y), block.text
        if not spots and font_px == smallest:
            return None
        if spots:
            if dark_outside is None:
                style = _other_style(style)
            else:
                dark_outside = not dark_outside
            unreadable += 1
        if not spots or unreadable % 2 == 0:    # neither style stood out at this size
            font_px = max(smallest, round(font_px * 0.85))
    return None


def _choose_backing(rng: random.Random, weights: tuple[float, ...] = ()) -> str:
    """``white``, ``grey`` or ``black``: the colour drawn behind a block."""
    colours = ("white", "grey", "black")
    return rng.choices(colours, weights=weights)[0] if weights else rng.choice(colours)


def _backing_grey(colour: str, rng: random.Random) -> int:
    return {"white": rng.randint(240, 255), "grey": rng.randint(110, 200),
            "black": rng.randint(0, 40)}[colour]


def place_side_text(gray: np.ndarray, mask: np.ndarray, occupied: np.ndarray,
                    corpus: list[str], fonts: list[Path], rng: random.Random,
                    config: SyntheticConfig) -> tuple[Box, str] | None:
    """Draw one tall column of text along the left or right page edge (det-v4).

    Either a title (large letters) or a long line of small editorial text,
    drawn on the page itself or on a white, grey or black strip that reaches
    the page edge. Each failed attempt tries the other edge with a column
    15 % shorter; text that doesn't stand out from the art switches between
    plain and outlined. Updates ``gray``, ``mask`` and ``occupied`` in place.

    Returns:
        The block's box and text, or ``None`` if it fits at neither edge.
    """
    page_h, page_w = gray.shape
    title = rng.random() < config.side_title_prob
    if title:
        font_path = _weighted_font(fonts, rng, config.lettering_font_weights)
        font_px = rng.randint(*config.side_title_font_px)
    else:
        font_path = pick_font(fonts, rng, config)
        font_px = rng.randint(*config.side_editorial_font_px)
    strip = _choose_backing(rng, config.side_strip_weights) \
        if rng.random() < config.side_strip_prob else ""
    style = {"white": "plain", "black": "panel"}.get(strip) \
        or rng.choice(("plain", "outlined", "inverted"))
    height = page_h * rng.uniform(*config.side_height)
    gap = round(page_w * rng.uniform(*config.side_edge_gap))
    text = _long_text(corpus, font_charset(font_path), max(2, int(height / font_px)), rng)
    right = rng.random() < 0.5
    for _ in range(config.fit_tries):
        if len(text) < 2:
            return None
        block = render_block([text], font_path, font_px, vertical=True, style=style, rng=rng,
                             furigana_prob=config.furigana_prob if title else 0.0, solid=True)
        h, w = block.stroke.shape
        if h < MIN_SIDE_ASPECT * w:
            return None
        pad = max(config.margin_px, round(font_px * 0.2))
        x0 = page_w - gap - w - pad if right else 0
        x1 = page_w if right else gap + w + pad
        if 0 <= x0 and x1 <= page_w and h + 2 * pad <= page_h:
            spots = find_any_free_spots(occupied[:, x0:x1], (h + 2 * pad, x1 - x0), rng,
                                        config.spot_tries)
            for _, top in spots:
                y = top + pad
                area = (slice(top, y + h + pad), slice(x0, x1))
                under = gray[area].copy()
                if strip:
                    gray[area] = _backing_grey(strip, rng)
                x = x0 + pad if right else gap
                if strip and is_visible(gray[y:y + h, x:x + w], block, config) or (
                        not strip and is_readable(gray[y:y + h, x:x + w], block, font_px,
                                                  font_px * 0.1, config)):
                    occupied[area] = True
                    return composite(gray, mask, block, x, y), block.text
                gray[area] = under
            if spots:
                style = _other_style(style)
        right = not right
        text = text[:int(len(text) * 0.85)]
    return None


def _note_block(ink: np.ndarray, look: str, text: str, rng: random.Random) -> RenderedBlock:
    """A pen note as a block: ``black``, ``white`` or ``outlined`` (white rim)."""
    if look == "white":
        value = rng.randint(225, 255)
        return RenderedBlock(ink, ink, value, value, text)
    value = rng.randint(0, 60)
    if look == "black":
        return RenderedBlock(ink, ink, value, value, text)
    rim = 2
    ink = np.pad(ink, rim)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1,) * 2)
    return RenderedBlock(ink, cv2.dilate(ink, kernel), value, 255, text)


def place_note(gray: np.ndarray, mask: np.ndarray, occupied: np.ndarray, corpus: list[str],
               fonts: list[Path], rng: random.Random, config: SyntheticConfig
               ) -> tuple[Box, str] | None:
    """Draw one pen-written note where it fits (det-v4).

    A paragraph or a short tilted aside in a handwriting font (any font if
    there is none), where little is drawn. A note that fits nowhere loses
    lines, then letters; on dark art it turns white, or gets a white rim.
    Updates ``gray``, ``mask`` and ``occupied`` in place.

    Returns:
        The note's box and text, or ``None`` if it fits nowhere.
    """
    pens = [f for f in fonts if font_style(f) == "handwriting"] or fonts
    font_path = rng.choice(pens)
    font_px = rng.randint(*config.note_font_px)
    paragraph = rng.random() < config.note_paragraph_prob
    count = rng.randint(*(config.note_paragraph_lines if paragraph else config.note_aside_lines))
    per_line = rng.randint(*(config.note_paragraph_chars if paragraph
                             else config.note_aside_chars))
    text = _long_text(corpus, font_charset(font_path), count * per_line, rng)
    lines = wrap(text, per_line, count)
    vertical = rng.random() < config.note_vertical_prob
    arrow = not paragraph and rng.random() < config.note_arrow_prob
    heart = rng.random() < config.note_heart_prob
    boxed = paragraph and rng.random() < config.note_box_prob
    limit = 3.0 if paragraph else config.note_rotation_deg
    rotation = rng.uniform(-limit, limit)
    looks = ["black", "white", "outlined"]
    busy = None if boxed else busy_map(gray)
    for _ in range(config.fit_tries):
        if not lines:
            return None
        try:
            ink = render_note(lines, font_path, font_px, vertical=vertical, rng=rng,
                              arrow=arrow, heart=heart, stagger=0.3 if paragraph else 1.0,
                              rotation=rotation)
        except ValueError:      # only blank glyphs
            return None
        block = _note_block(ink, looks[0], "".join(lines), rng)
        h, w = block.stroke.shape
        pad = config.margin_px + (font_px // 2 if boxed else 0)
        spots = find_any_free_spots(occupied, (h + 2 * pad, w + 2 * pad), rng,
                                    config.spot_tries, busy, config.note_max_busy)
        if not spots:
            lines = _fewer_letters(lines)
            continue
        spot = next(((left, top) for left, top in spots if boxed or is_readable(
            gray[top + pad:top + pad + h, left + pad:left + pad + w], block, font_px,
            font_px * 0.2, config)), None)
        if spot is None:
            looks.append(looks.pop(0))
            continue
        x, y = spot[0] + pad, spot[1] + pad
        area = Box(spot[0], spot[1], x + w + pad, y + h + pad)
        occupied[area.y0:area.y1, area.x0:area.x1] = True
        if boxed:       # inset, as the border is drawn on both sides of the edge
            inset = config.margin_px
            draw_frame(gray, Box(area.x0 + inset, area.y0 + inset, area.x1 - inset,
                                 area.y1 - inset), rng)
        return composite(gray, mask, block, x, y), block.text
    return None


def _fewer_letters(lines: list[str]) -> list[str]:
    """``lines`` with a third fewer lines, or a last line a third shorter; may be empty."""
    if len(lines) > 1:
        return lines[:len(lines) * 2 // 3]
    return [lines[0][:len(lines[0]) * 2 // 3]] if len(lines[0]) > 2 else []


def place_paragraph(gray: np.ndarray, mask: np.ndarray, occupied: np.ndarray, corpus: list[str],
                    fonts: list[Path], rng: random.Random, config: SyntheticConfig
                    ) -> tuple[Box, str] | None:
    """Draw one printed paragraph where it fits (det-v4).

    Several even lines in a text font (any font if there is none), mostly
    horizontal, like captions, contents and publisher pages. It lies on the
    page where little is drawn, or on a drawn box. A paragraph that fits
    nowhere loses lines, then letters; one that can't be read gets a white
    box. Updates ``gray``, ``mask`` and ``occupied`` in place.

    Returns:
        The paragraph's box and text, or ``None`` if it fits nowhere.
    """
    print_fonts = [f for f in fonts if font_style(f) in ("gothic", "mincho", "rounded")] or fonts
    font_path = rng.choice(print_fonts)
    font_px = rng.randint(*config.paragraph_font_px)
    per_line = rng.randint(*config.paragraph_chars)
    count = rng.randint(*config.paragraph_lines)
    lines = wrap(_long_text(corpus, font_charset(font_path), count * per_line, rng),
                 per_line, count)
    if not lines:
        return None
    lines[-1] = lines[-1][:rng.randint(1, len(lines[-1]))]
    vertical = rng.random() < config.paragraph_vertical_prob
    backing = _choose_backing(rng) if rng.random() < config.paragraph_box_prob else ""
    spacing = rng.uniform(*config.paragraph_line_spacing)
    busy = busy_map(gray)
    for _ in range(config.fit_tries):
        if not lines:
            return None
        style = "panel" if backing == "black" else "plain"
        block = render_block(lines, font_path, font_px, vertical=vertical, style=style, rng=rng,
                             line_spacing=(spacing, spacing), solid=True)
        h, w = block.stroke.shape
        pad = config.margin_px + (round(font_px * 0.5) if backing else 0)
        spots = find_any_free_spots(occupied, (h + 2 * pad, w + 2 * pad), rng, config.spot_tries,
                                    None if backing else busy, config.note_max_busy)
        if not spots:
            lines = _fewer_letters(lines)
            continue
        spot = next(((left, top) for left, top in spots if backing or is_readable(
            gray[top + pad:top + pad + h, left + pad:left + pad + w], block, font_px,
            font_px * 0.2, config)), None)
        if spot is None:
            backing = "white"
            continue
        x, y = spot[0] + pad, spot[1] + pad
        area = (slice(spot[1], y + h + pad), slice(spot[0], x + w + pad))
        occupied[area] = True
        if backing:
            gray[area] = _backing_grey(backing, rng)
        return composite(gray, mask, block, x, y), block.text
    return None


def make_blank_synthetic_page(shape: tuple[int, int], corpus: list[str], fonts: list[Path],
                              rng: random.Random, config: SyntheticConfig
                              ) -> tuple[np.ndarray, np.ndarray, list[Box], list[str]]:
    """A page of plain paper with printed paragraphs or long pen-written notes.

    Like :func:`make_synthetic_page`, but nothing on it comes from a real
    page. Either kind may share the page with large lettering.
    """
    gray, margin = blank_page(shape, rng)
    mask = np.full(shape, BACKGROUND, np.uint8)
    occupied = np.ones(shape, bool)
    occupied[margin:shape[0] - margin, margin:shape[1] - margin] = False
    if rng.random() < config.blank_note_prob:
        config = replace(config, note_paragraph_prob=0.85)
        place, count = place_note, rng.randint(*config.notes)
    else:
        place, count = place_paragraph, rng.randint(*config.paragraphs)
    jobs = [place] * count
    if rng.random() < config.lettering_prob:
        jobs.append(place_lettering)
    placed = [job(gray, mask, occupied, corpus, fonts, rng, config) for job in jobs]
    boxes = [found[0] for found in placed if found]
    texts = [found[1] for found in placed if found]
    return degrade(gray, rng, config), mask, boxes, texts


def make_synthetic_page(base: PageRecord, base_dir: Path, corpus: list[str],
                        fonts: list[Path], rng: random.Random,
                        config: SyntheticConfig | None = None,
                        avoid: list[list[int]] | None = None
                        ) -> tuple[np.ndarray, np.ndarray, list[Box], list[str]]:
    """Add synthetic text blocks to one exported page.

    Args:
        avoid: Extra ``[x0, y0, x1, y1]`` regions to keep free (e.g. the
            page's unlabelled text from :mod:`training.detection.train.hints`).

    Returns:
        ``(gray, mask, new_boxes, new_texts)``; ``gray``/``mask`` include the
        page's real content and labels, the lists hold only the added blocks.
    """
    config = config or SyntheticConfig()
    gray = read_gray(base_dir / base.image)
    mask = read_gray(base_dir / base.mask)
    occupied = mask != BACKGROUND
    for x0, y0, x1, y1 in list(base.boxes) + list(avoid or []):
        occupied[y0:y1, x0:x1] = True
    boxes: list[Box] = []
    texts: list[str] = []
    # Placed first, while there is room; nothing is drawn from rng when off.
    for prob, place in ((config.side_text_prob, place_side_text),
                        (config.lettering_prob, place_lettering)):
        if prob > 0 and rng.random() < prob:
            placed = place(gray, mask, occupied, corpus, fonts, rng, config)
            if placed:
                boxes.append(placed[0])
                texts.append(placed[1])
    for prob, count, place in ((config.paragraph_prob, config.paragraphs, place_paragraph),
                               (config.note_prob, config.notes, place_note)):
        if prob > 0 and rng.random() < prob:
            for _ in range(rng.randint(*count)):
                placed = place(gray, mask, occupied, corpus, fonts, rng, config)
                if placed:
                    boxes.append(placed[0])
                    texts.append(placed[1])
    for _ in range(rng.randint(*config.blocks)):
        # Only draw for the det-v3 kinds when they are on, so older settings
        # make exactly the pages they made before.
        kind = "text"
        if config.shout_prob > 0 and rng.random() < config.shout_prob:
            kind = "shout"
        elif config.title_prob > 0 and rng.random() < config.title_prob:
            kind = "title"
        if kind == "text":
            font_path = pick_font(fonts, rng, config)
        else:
            weights = config.shout_font_weights if kind == "shout" else config.title_font_weights
            font_path = _weighted_font(fonts, rng, weights)
        charset = font_charset(font_path)
        text = usable_text(rng.choice(corpus), charset)
        if not text:
            continue
        mark, mark_gap, frame = "", 0.0, False
        if kind == "shout":
            lines = [text[:rng.randint(*config.shout_chars)]
                     + _ending(charset, SHOUT_ENDINGS, rng)]
            font_px = rng.randint(*config.shout_font_px)
            style = _choose_style(rng, config)
            rotation = rng.uniform(-config.shout_rotation_deg, config.shout_rotation_deg)
            vertical = rng.random() < config.vertical_prob
            if rng.random() < config.shout_mark_prob:
                mark, mark_gap = _ending(charset, LOOSE_MARKS, rng), rng.uniform(0.3, 0.9)
            furigana_prob, furigana_above = 0.0, False
        elif kind == "title":
            lines = [text[:rng.randint(*config.title_chars)]]
            font_px = rng.randint(*config.title_font_px)
            style = _choose_style(rng, config)
            rotation = 0.0
            vertical = rng.random() < config.title_vertical_prob
            furigana_prob, furigana_above = config.title_furigana_prob, True
            frame = rng.random() < config.title_frame_prob
        else:
            big = rng.random() < config.big_text_prob
            if big:
                lines = [text[:rng.randint(*config.big_chars)]]
                font_px = rng.randint(*config.big_font_px)
            else:
                lines = wrap(text, rng.randint(*config.chars_per_line),
                             rng.randint(*config.lines))
                font_px = rng.randint(*config.font_px)
            style = _choose_style(rng, config)
            rotation = rng.uniform(-config.rotation_deg, config.rotation_deg) \
                if rng.random() < config.rotation_prob else 0.0
            vertical = rng.random() < config.vertical_prob
            furigana_prob, furigana_above = config.furigana_prob, False
        if style in PATTERN_STYLES and font_px < MIN_PATTERN_PX:
            style = "hollow"
        if style in TITLE_STYLES and font_px < MIN_TITLE_PX:
            style = "outlined"
        block = render_block(lines, font_path, font_px, vertical=vertical, style=style,
                             rng=rng, furigana_prob=furigana_prob, rotation=rotation,
                             mark=mark, mark_gap=mark_gap, furigana_above=furigana_above)
        bubble = style == "plain" and not frame and rng.random() < config.bubble_prob
        panel = style == "panel"
        h, w = block.stroke.shape
        if bubble:
            grow = (round(h * 0.25) + 8, round(w * 0.35) + 8)
        elif panel or frame:
            grow = (round(h * 0.15) + 6, round(w * 0.15) + 6)
        else:
            grow = (0, 0)
        footprint = (h + 2 * grow[0] + 2 * config.margin_px,
                     w + 2 * grow[1] + 2 * config.margin_px)
        spot = find_free_spot(occupied, footprint, rng, config.placement_tries)
        if spot is None:
            continue
        fx, fy = spot
        x, y = fx + config.margin_px + grow[1], fy + config.margin_px + grow[0]
        backed = bubble or panel or frame
        if not backed and not is_visible(gray[y:y + h, x:x + w], block, config):
            continue
        occupied[fy:fy + footprint[0], fx:fx + footprint[1]] = True
        if backed:
            area = Box(fx + config.margin_px, fy + config.margin_px,
                       fx + footprint[1] - config.margin_px, fy + footprint[0] - config.margin_px)
            if panel:
                draw_panel(gray, area, rng)
            elif frame:
                draw_frame(gray, area, rng)
            else:
                draw_bubble(gray, area, rng)
        boxes.append(composite(gray, mask, block, x, y))
        texts.append(block.text)
    return degrade(gray, rng, config), mask, boxes, texts


_WORKER: dict = {}


def _init_worker(records: list[PageRecord], base_dir: Path, corpus: list[str],
                 fonts: list[Path], config: SyntheticConfig | None, split_dir: Path,
                 seed: int, avoid: dict[str, list[list[int]]] | None = None) -> None:
    cv2.setNumThreads(1)  # one process per CPU already; nested threads oversubscribe
    _WORKER.update(records=records, base_dir=base_dir, corpus=corpus, fonts=fonts,
                   config=config, split_dir=split_dir, seed=seed, avoid=avoid or {})


def _make_one(n: int) -> tuple[str, int]:
    """Build and write synthetic page ``n``; returns its JSON line and block count."""
    w = _WORKER
    rng = random.Random(w["seed"] * 1_000_003 + n)
    base = rng.choice(w["records"])
    config = w["config"] or SyntheticConfig()
    if config.blank_page_prob > 0 and rng.random() < config.blank_page_prob:
        # Only the size comes from the real page: no labels, and no book, so
        # training doesn't look up that page's hints.
        base = PageRecord(id="", image="", mask="", source="synthetic", width=base.width,
                          height=base.height)
        gray, mask, boxes, texts = make_blank_synthetic_page(
            (base.height, base.width), w["corpus"], w["fonts"], rng, config)
    else:
        gray, mask, boxes, texts = make_synthetic_page(base, w["base_dir"], w["corpus"],
                                                       w["fonts"], rng, config,
                                                       w["avoid"].get(base.id))
    sid = f"syn_{n:06d}"
    record = PageRecord(
        id=sid, image=f"images/{sid}.jpg", mask=f"masks/{sid}.png", source="synthetic",
        width=gray.shape[1], height=gray.shape[0],
        boxes=base.boxes + [box.as_list() for box in boxes],
        texts=base.texts + texts,
        box_status=base.box_status + ["pass"] * len(boxes),
        book=base.book, index=base.index, side=base.side,
    )
    write_image(w["split_dir"] / record.image, gray)
    write_image(w["split_dir"] / record.mask, mask)
    return record.to_json() + "\n", len(boxes)


def make_synthetic_set(export_dir: Path, out: Path, count: int, fonts: list[Path], *,
                       split: str = "train", seed: int = 0,
                       config: SyntheticConfig | None = None, workers: int = 1,
                       hints: dict[str, PageHint] | None = None,
                       skip_unlabelled_ends: bool = False) -> int:
    """Write ``count`` synthetic pages built from the exported ``split``.

    Reads ``export_dir/manga109/<split>/labels.jsonl`` and writes
    ``out/synthetic/<split>/{images,masks,labels.jsonl}``. With ``hints``,
    each base page's ignore regions are kept free of drawn text. Page ``n`` depends
    only on ``seed`` and ``n``, so the result is the same for any number of
    ``workers`` (processes). ``skip_unlabelled_ends`` builds on no cover,
    contents or publisher page without labels
    (:mod:`training.detection.dataset.ends`).

    Returns:
        The number of synthetic text blocks drawn.

    Raises:
        ValueError: if there are no fonts or no exported pages/text.
    """
    if not fonts:
        raise ValueError("No fonts given (run the fonts download first)")
    base_dir = export_dir / "manga109" / split
    records = read_labels(base_dir / "labels.jsonl")
    if skip_unlabelled_ends:
        records = without_unlabelled_ends(records)
    corpus = [text for record in records for text in record.texts if len(text.strip()) > 1]
    if not records or not corpus:
        raise ValueError(f"No exported pages or text in {base_dir}")
    split_dir = out / "synthetic" / split
    avoid = {page: hint.ignore for page, hint in (hints or {}).items() if hint.ignore}
    args = (records, base_dir, corpus, fonts, config, split_dir, seed, avoid)
    if workers > 1:
        import multiprocessing

        # Spawned workers inherit these before NumPy/OpenCV start their thread
        # pools: 100+ workers x one thread per CPU exhausts the thread limit.
        names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        saved = {name: os.environ.get(name) for name in names}
        for name in names:
            os.environ.setdefault(name, "1")
        try:
            with multiprocessing.get_context("spawn").Pool(workers, _init_worker, args) as pool:
                results = pool.map(_make_one, range(count),
                                   chunksize=max(1, count // (workers * 8)))
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    else:
        _init_worker(*args)
        results = [_make_one(n) for n in range(count)]
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "labels.jsonl").write_text("".join(line for line, _ in results),
                                            encoding="utf-8")
    blocks = sum(count for _, count in results)
    logger.info("Wrote %d synthetic pages with %d text blocks to %s", count, blocks, split_dir)
    return blocks
