"""Draw one text as manga lettering: columns or rows, furigana, side-by-side ``!!``.

The label and the picture differ in small ways, as in print: the label ``!!`` is two
full-width marks or one cell with both, ``…`` is one or two characters long, ``♡`` may be
filled. :func:`to_cells` makes those choices; nothing is ever left out of the picture.
Furigana is drawn beside the kanji but isn't part of the label, as in Manga109.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from training.detection.synthetic.handwriting import smooth_noise

from .corpus import is_kanji

SCALE = 3
"""Letters are drawn this much larger, then shrunk, like a scan."""
_HIRAGANA = "".join(chr(c) for c in range(0x3042, 0x3094) if chr(c) not in "ぃぅぇぉっゃゅょゎゐゑ")
_TOKENS = re.compile(r"[!?]{2,3}|(?<![0-9])[0-9]{2}(?![0-9])|.", re.DOTALL)
_NO_LINE_START = frozenset("、。…!?ー〜♡♪」』)っゃゅょぁぃぅぇぉッャュョァィゥェォ・―々\"")
_NO_LINE_END = frozenset("「『(〔《")
_VARIANTS: dict[str, tuple[str, ...]] = {
    "…": ("…", "……", "………", "・・・"), "―": ("―", "――", "――"), "♡": ("♡", "♥"),
    "○": ("○", "◯"), "〜": ("〜", "～"), "・": ("・",),
}
_UPRIGHT_MARKS = "ー―〜～…‥-－"
"""Marks that run along the line, so they must stand upright in a column."""
_ARROWS = frozenset("←↑→↓↖↗↘↙⇒⇐⇑⇓")
"""Never turned with the column, as many fonts do: the label says where they point."""
_LOOKALIKES = {"俠": "侠", "剝": "剥", "禱": "祷", "塡": "填", "◎": "◯"}
"""Some fonts draw the first character exactly like the second."""
_FAULTY = {"SlacksideOne-Regular.ttf": frozenset("↓⇒")}
"""Glyphs that show something else, such as a down arrow that points up."""
_DISPLAY_FORMS = {"!": "！", "?": "？"}


class CannotDrawError(ValueError):
    """The font lacks a character of the text."""


@dataclass(frozen=True, slots=True)
class Cell:
    """One letter cell: ``pair`` cells hold two or three marks side by side."""

    text: str
    pair: bool = False


@dataclass(frozen=True, slots=True)
class Look:
    """How a text is lettered. Lengths are in letter sizes unless they say ``px``."""

    font: Path
    font_px: float
    vertical: bool = True
    kana_font: Path | None = None
    """Print often sets kana in an antique face and kanji in a gothic one."""
    weight: int = 500
    """Stroke weight, for variable fonts only."""
    line_gap: float = 0.3
    tracking: float = 0.0
    furigana: float = 0.0
    """Share of kanji groups with furigana."""
    outline: float = 0.0
    shaky: float = 0.0
    """Hand-lettered unevenness: 0 for print, about 1 for a careless hand."""
    stagger: float = 0.0
    """Largest random indent of a line."""
    rotation: float = 0.0


@lru_cache(maxsize=128)
def drawable_chars(font: Path) -> frozenset[str]:
    """Characters ``font`` has a visible glyph for."""
    with TTFont(str(font), fontNumber=0, lazy=True) as opened:
        cmap = opened.getBestCmap()
        if "loca" not in opened:
            return frozenset(map(chr, cmap))
        # An empty glyph takes no bytes. Parsing the glyphs themselves takes seconds per font.
        ends = opened["loca"].locations
        ids = {code: opened.getGlyphID(name) for code, name in cmap.items()}
        return frozenset(chr(code) for code, glyph in ids.items() if ends[glyph] < ends[glyph + 1])


def _ink(font: ImageFont.FreeTypeFont, char: str, direction: str = "ltr") -> np.ndarray:
    """The drawn pixels of one character, cropped to its ink."""
    size = round(font.size)
    canvas = Image.new("L", (3 * size, 3 * size), 0)
    ImageDraw.Draw(canvas).text((size, size), char, font=font, fill=255, direction=direction)
    return np.asarray(canvas.crop(canvas.getbbox() or (0, 0, 1, 1)))


@lru_cache(maxsize=256)
def usable_chars(font: Path, vertical: bool) -> frozenset[str]:
    """:func:`drawable_chars` without those ``font`` would draw as something else.

    Some fonts have no upright ``ー`` or ``―``: in a column it would look like the kanji
    ``一``. Others draw an old kanji form like the modern one, or an arrow wrongly.
    """
    chars = drawable_chars(font)
    loaded = _load(font, 48, 500)
    wrong = {old for old, new in _LOOKALIKES.items() if {old, new} <= chars
             and np.array_equal(_ink(loaded, old), _ink(loaded, new))}
    if vertical:
        for mark in chars.intersection(_UPRIGHT_MARKS):
            height, width = _ink(loaded, mark, "ttb").shape
            if width > height:
                wrong.add(mark)
    return chars - wrong - _FAULTY.get(font.name, frozenset())


def _wide(char: str) -> str:
    """The full-width form of an ASCII character."""
    return _DISPLAY_FORMS.get(char, chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char)


def _forms(char: str) -> tuple[str, ...]:
    if char == '"':
        return ("〝", "〟", '"')
    return _VARIANTS.get(char, (_wide(char), char) if _wide(char) != char else (char,))


def can_draw(char: str, chars: frozenset[str]) -> bool:
    """Whether a font with ``chars`` can show ``char`` in one of its printed forms."""
    return char == " " or any(set(form) <= chars for form in _forms(char))


def to_cells(line: str, chars: frozenset[str], vertical: bool, rng: random.Random) -> list[Cell]:
    """Split ``line`` into cells, choosing a printed form for each symbol.

    Raises:
        CannotDrawError: if ``chars`` has no form of a character.
    """
    cells = []
    for token in _TOKENS.findall(line):
        if len(token) > 1:
            if vertical and set(token) <= chars and rng.random() < 0.85:
                cells.append(Cell(token, pair=True))
                continue
            parts = list(token)
        else:
            parts = [token]
        for char in parts:
            if char == " ":
                cells.append(Cell(" "))
                continue
            forms = [form for form in _forms(char) if set(form) <= chars]
            if not forms:
                raise CannotDrawError(f"No glyph for {char!r}")
            if char == '"':
                nth = sum(cell.text in "〝〟" for cell in cells)
                form = "〝〟"[nth % 2] if {"〝", "〟"} <= chars else '"'
            elif "!" <= char <= "~":
                form = forms[0] if vertical or rng.random() < 0.7 else forms[-1]
            else:
                form = rng.choice(forms)
            cells.extend(Cell(part) for part in form)
    return cells


def _starts_phrase(text: str, at: int) -> bool:
    if text[at] in _NO_LINE_START or text[at - 1] in _NO_LINE_END:
        return False
    return (is_kanji(text[at]) and not is_kanji(text[at - 1])) or text[at - 1] in "、。…!?"


def break_lines(text: str, count: int, rng: random.Random) -> list[str]:
    """Break ``text`` into about ``count`` lines, never before a mark or small kana.

    A break moves to a nearby phrase start (a kanji after kana, or after a mark) if there
    is one, as letterers do.
    """
    if count <= 1 or len(text) < 2:
        return [text]
    lines, start = [], 0
    target = len(text) / count
    while len(text) - start > 1.4 * target and len(lines) < count - 1:
        cut = start + max(1, round(target * rng.uniform(0.75, 1.25)))
        near = [at for at in (cut, cut + 1, cut - 1, cut + 2, cut - 2)
                if start < at < len(text) and _starts_phrase(text, at)]
        cut = near[0] if near else cut
        while cut < len(text) and (text[cut] in _NO_LINE_START or text[cut - 1] in _NO_LINE_END
                                   or " " in text[cut - 1:cut + 1]
                                   or text[cut - 1:cut + 1].isascii()):
            cut += 1
        if cut >= len(text):
            break
        lines.append(text[start:cut])
        start = cut
    return [*lines, text[start:]]


@lru_cache(maxsize=192)
def _load(font: Path, px: int, weight: int) -> ImageFont.FreeTypeFont:
    loaded = ImageFont.truetype(str(font), px)
    try:
        axes = loaded.get_variation_axes()
    except OSError:
        return loaded  # Not a variable font.
    loaded.set_variation_by_axes([min(max(weight, axes[0]["minimum"]), axes[0]["maximum"])])
    return loaded


def _px(size: float) -> int:
    """Whole, even pixel sizes, so loaded fonts are reused."""
    return max(8, round(size / 2) * 2)


@dataclass(frozen=True, slots=True)
class _Glyph:
    x: float
    y: float
    text: str
    font: ImageFont.FreeTypeFont
    anchor: str
    direction: str


def _furigana(line: list[Cell], look: Look, rng: random.Random) -> list[tuple[int, int, str]]:
    """``(first cell, cells, kana)`` for some of the line's kanji groups.

    The readings are random kana: the model only has to learn to skip them.
    """
    groups, start = [], None
    for i, cell in enumerate([*line, Cell("")]):
        kanji = bool(cell.text) and is_kanji(cell.text)
        if kanji and start is None:
            start = i
        elif not kanji and start is not None:
            if rng.random() < look.furigana:
                size = i - start
                kana = "".join(rng.choice(_HIRAGANA)
                               for _ in range(sum(rng.choice((1, 2, 2, 3)) for _ in range(size))))
                groups.append((start, size, kana[:round(2.6 * size)]))
            start = None
    return groups


def _place(lines: list[list[Cell]], look: Look, rng: random.Random) -> list[_Glyph]:
    """Lay out all glyphs around the origin, in enlarged pixels."""
    em = look.font_px * SCALE
    size = _px(em)
    fonts = {False: look.font, True: look.kana_font or look.font}
    direction = "ttb" if look.vertical else "ltr"
    anchor = "st" if look.vertical else "ls"
    small = _px(em * 0.48)
    small_font = _load(fonts[True], small, look.weight)
    glyphs = []
    for n, line in enumerate(lines):
        across = n * em * (1 + look.line_gap)
        along = em * rng.uniform(0, look.stagger)
        starts = []
        for cell in line:
            starts.append(along)
            if cell.text == " ":
                along += em * 0.4
                continue
            is_mixed = not is_kanji(cell.text[0])
            wobble = 1 + rng.uniform(-0.09, 0.09) * look.shaky
            font = _load(fonts[is_mixed], _px(size * wobble), look.weight)
            a = along + em * rng.uniform(-0.04, 0.04) * look.shaky
            b = across + em * rng.uniform(-0.06, 0.06) * look.shaky
            if cell.pair:
                width = font.getlength(cell.text)
                fitted = _load(fonts[is_mixed], _px(font.size * min(1.0, 1.1 * em / width)),
                               look.weight)
                glyphs.append(_Glyph(-b, a + em / 2, cell.text, fitted, "mm", "ltr"))
                advance = em
            elif look.vertical and cell.text in _ARROWS:
                glyphs.append(_Glyph(-b, a + em / 2, cell.text, font, "mm", "ltr"))
                advance = em
            elif look.vertical:
                glyphs.append(_Glyph(-b, a, cell.text, font, anchor, direction))
                advance = em
            else:
                glyphs.append(_Glyph(a, b + em * 0.88, cell.text, font, anchor, direction))
                advance = font.getlength(cell.text)
            along += advance * (1 + look.tracking)
        starts.append(along)
        for first, count, kana in _furigana(line, look, rng):
            begin, end = starts[first], starts[first + count]
            pitch = max(small, (end - begin) / len(kana)) if len(kana) > 1 else small
            at = (begin + end - pitch * len(kana)) / 2 + (pitch - small) / 2
            for i, char in enumerate(kana):
                if look.vertical:
                    glyphs.append(_Glyph(-across + em * 0.5 + small * 0.55, at + i * pitch,
                                         char, small_font, "st", "ttb"))
                else:
                    glyphs.append(_Glyph(at + i * pitch, across - small * 0.1,
                                         char, small_font, "ls", "ltr"))
    return glyphs


def _layer(glyphs: list[_Glyph], size: tuple[int, int], shift: tuple[float, float],
           stroke: int) -> np.ndarray:
    layer = Image.new("L", size, 0)
    draw = ImageDraw.Draw(layer)
    for glyph in glyphs:
        draw.text((glyph.x + shift[0], glyph.y + shift[1]), glyph.text, font=glyph.font, fill=255,
                  anchor=glyph.anchor, direction=glyph.direction, stroke_width=stroke)
    return np.asarray(layer)


def _warp(layers: list[np.ndarray], em: float, amount: float, rng: random.Random
          ) -> list[np.ndarray]:
    noise = np.random.default_rng(rng.getrandbits(64))
    shape = layers[0].shape
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    xs += amount * smooth_noise(shape, em * 0.6, noise)
    ys += amount * smooth_noise(shape, em * 0.6, noise)
    return [cv2.remap(layer, xs, ys, cv2.INTER_LINEAR) for layer in layers]


def render_text(text: str, line_count: int, look: Look, rng: random.Random
                ) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``text``; return coverage maps (0..1) of the letters and of letters plus outline.

    Both are cropped to the ink, furigana and outline included.

    Raises:
        CannotDrawError: if a font lacks a character.
    """
    chars = usable_chars(look.font, look.vertical)
    if look.kana_font:
        kana_chars = usable_chars(look.kana_font, look.vertical)
        chars = frozenset(c for c in chars | kana_chars
                          if c in (chars if is_kanji(c) else kana_chars))
    lines = [to_cells(line, chars, look.vertical, rng)
             for line in break_lines(text, line_count, rng)]
    glyphs = _place(lines, look, rng)
    stroke = round(look.outline * look.font_px * SCALE)
    if look.outline:
        stroke = max(SCALE, stroke)
    boxes = [g.font.getbbox(g.text, anchor=g.anchor, direction=g.direction) for g in glyphs]
    margin = stroke + round(look.font_px * SCALE * 0.3) + SCALE
    left = min(g.x + b[0] for g, b in zip(glyphs, boxes, strict=True)) - margin
    top = min(g.y + b[1] for g, b in zip(glyphs, boxes, strict=True)) - margin
    right = max(g.x + b[2] for g, b in zip(glyphs, boxes, strict=True)) + margin
    bottom = max(g.y + b[3] for g, b in zip(glyphs, boxes, strict=True)) + margin
    size = (round(right - left), round(bottom - top))
    fill = _layer(glyphs, size, (-left, -top), 0)
    layers = [fill, np.maximum(fill, _layer(glyphs, size, (-left, -top), stroke))] \
        if stroke else [fill]
    if look.shaky:
        layers = _warp(layers, look.font_px * SCALE, look.font_px * SCALE * 0.05 * look.shaky, rng)
    if look.rotation:
        layers = [np.asarray(Image.fromarray(layer).rotate(
            look.rotation, resample=Image.BILINEAR, expand=True)) for layer in layers]
    small = (max(1, layers[0].shape[1] // SCALE), max(1, layers[0].shape[0] // SCALE))
    layers = [cv2.resize(layer, small, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
              for layer in layers]
    ys, xs = np.nonzero(layers[-1] > 0.05)
    if not ys.size:
        raise CannotDrawError("Nothing was drawn")
    crop = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return layers[0][crop], layers[-1][crop]
