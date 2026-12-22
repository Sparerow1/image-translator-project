"""Pen-written notes for synthetic pages: uneven letters, arrows, hearts (D10, det-v4).

Handwriting *fonts* alone look too tidy: every あ is the same, on a straight
line, with an even stroke. Real author notes and diary pages have letters of
uneven size and tilt on drifting lines, drawn with a thin pen whose stroke
swells and fades. :func:`render_note` gets there from a font in three steps:

1. each letter is drawn on its own, with a random size, tilt and offset;
2. the whole note is bent by a smooth random warp, so strokes turn crooked;
3. the stroke is thinned and thickened by a smooth random pattern.

A note can carry a hand-drawn arrow (pointing at what it comments on) and a
heart. Both belong to the note, so they count as its text (D10).

Everything is drawn at :data:`SCALE` times the size and scaled down, which
keeps thin strokes smooth.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCALE = 3
"""Oversampling while drawing."""
MIN_LABELLED_INK = 0.75
"""Least share of a note's ink in pixels at least half covered (the ones a mask labels)."""


@dataclass(frozen=True, slots=True)
class PenConfig:
    """How uneven the pen is; lengths are in font sizes."""

    size_jitter: float = 0.12
    """Largest change of a letter's size, as a share of it."""
    tilt_deg: float = 7.0
    offset: float = 0.06
    drift: float = 0.25
    """How far a line wanders off straight."""
    warp: float = 0.05
    """Typical shift of the stroke-bending warp."""
    weight_px: float = 0.5
    """How much strokes thicken or thin, in page pixels."""
    line_spacing: tuple[float, float] = (1.1, 1.5)
    arrow_length: tuple[float, float] = (1.0, 3.0)


def _smooth_noise(shape: tuple[int, int], period: float, noise: np.random.Generator
                  ) -> np.ndarray:
    """Smooth random values in about -1..1 that change over ``period`` pixels."""
    grid = (max(2, math.ceil(shape[0] / period) + 1), max(2, math.ceil(shape[1] / period) + 1))
    coarse = noise.uniform(-1, 1, grid).astype(np.float32)
    return cv2.resize(coarse, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def _draw_letter(canvas: np.ndarray, letter: str, font: ImageFont.FreeTypeFont, x: float,
                 y: float, tilt: float, direction: str) -> None:
    """Add one letter, its cell's top-left corner at ``(x, y)``, tilted by ``tilt`` degrees."""
    size = round(font.size)
    cell = Image.new("L", (2 * size, 2 * size), 0)
    ImageDraw.Draw(cell).text((size // 2, size // 2), letter, font=font, fill=255,
                              direction=direction)
    if tilt:
        cell = cell.rotate(tilt, resample=Image.BILINEAR)
    left, top = round(x) - size // 2, round(y) - size // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(canvas.shape[1], left + 2 * size), min(canvas.shape[0], top + 2 * size)
    if x0 < x1 and y0 < y1:
        part = np.asarray(cell)[y0 - top:y1 - top, x0 - left:x1 - left]
        np.maximum(canvas[y0:y1, x0:x1], part, out=canvas[y0:y1, x0:x1])


def draw_arrow(canvas: np.ndarray, start: tuple[float, float], end: tuple[float, float],
               width: int, rng: random.Random) -> None:
    """Draw a slightly curved pen arrow from ``start`` to ``end`` (255 on ``canvas``)."""
    (x0, y0), (x1, y1) = start, end
    length = math.hypot(x1 - x0, y1 - y0)
    bend = rng.uniform(-0.25, 0.25)
    mid = ((x0 + x1) / 2 - bend * (y1 - y0), (y0 + y1) / 2 + bend * (x1 - x0))
    steps = np.linspace(0, 1, 24)[:, None]
    curve = ((1 - steps) ** 2 * np.array(start) + 2 * steps * (1 - steps) * np.array(mid)
             + steps ** 2 * np.array(end))
    cv2.polylines(canvas, [np.round(curve).astype(np.int32)], False, 255, width, cv2.LINE_AA)
    back = math.atan2(mid[1] - y1, mid[0] - x1)
    head = length * rng.uniform(0.2, 0.4)
    sides = [(x1 + head * math.cos(back + turn), y1 + head * math.sin(back + turn))
             for turn in (rng.uniform(0.35, 0.7), -rng.uniform(0.35, 0.7))]
    points = np.round(np.array([sides[0], end, sides[1]])).astype(np.int32)
    if rng.random() < 0.3:
        cv2.fillPoly(canvas, [points], 255, cv2.LINE_AA)
    else:
        cv2.polylines(canvas, [points], False, 255, width, cv2.LINE_AA)


def draw_heart(canvas: np.ndarray, center: tuple[float, float], size: float, width: int,
               rng: random.Random) -> None:
    """Draw a heart about ``size`` pixels wide, filled or as an outline."""
    t = np.linspace(0, 2 * math.pi, 40)
    xs = 16 * np.sin(t) ** 3
    ys = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    angle = math.radians(rng.uniform(-25, 25))
    unit = size / 32
    points = np.stack([center[0] + unit * (xs * math.cos(angle) - ys * math.sin(angle)),
                       center[1] + unit * (xs * math.sin(angle) + ys * math.cos(angle))], 1)
    points = np.round(points).astype(np.int32)
    if rng.random() < 0.5:
        cv2.fillPoly(canvas, [points], 255, cv2.LINE_AA)
    else:
        cv2.polylines(canvas, [points], True, 255, width, cv2.LINE_AA)


def _uneven_stroke(ink: np.ndarray, period: float, amount: float, noise: np.random.Generator
                   ) -> np.ndarray:
    """Thicken and thin the strokes of ``ink`` (0..1) by up to ``amount`` pixels."""
    solid = (ink > 0.5).astype(np.uint8)
    # Signed distance to the stroke edge, moved in and out by smooth noise.
    edge = cv2.distanceTransform(solid, cv2.DIST_L2, 3) \
        - cv2.distanceTransform(1 - solid, cv2.DIST_L2, 3)
    moved = edge + amount * _smooth_noise(ink.shape, period, noise)
    # Never thinner than the middle of the original stroke.
    return np.maximum(np.clip(moved + 0.5, 0, 1), ink * (edge >= amount)).astype(np.float32)


def _shrink(ink: np.ndarray) -> np.ndarray:
    height, width = ink.shape
    return cv2.resize(ink, (max(1, width // SCALE), max(1, height // SCALE)),
                      interpolation=cv2.INTER_AREA)


def labelled_ink(ink: np.ndarray) -> float:
    """Share of the ink that lies in pixels at least half covered."""
    total = float(ink.sum())
    return float(ink[ink > 0.5].sum()) / total if total else 0.0


def render_note(lines: list[str], font_path: Path, font_px: int, *, vertical: bool,
                rng: random.Random, arrow: bool = False, heart: bool = False,
                stagger: float = 0.0, rotation: float = 0.0,
                config: PenConfig | None = None) -> np.ndarray:
    """Draw ``lines`` as a pen-written note.

    Args:
        lines: Text the font can draw; the first line is the top row, or the
            rightmost column when ``vertical``.
        font_px: Letter size in page pixels.
        arrow: Add an arrow that starts next to the text and points away.
        heart: Add a small heart after the last letter.
        stagger: Largest random indent of a line, in font sizes.
        rotation: Tilt of the whole note in degrees. Done here, before the
            note is scaled down: tilting the finished note would blur its
            thin strokes until the mask misses them.

    Returns:
        A tightly cropped float32 coverage map (0..1). Strokes too faint to be
        labelled are thickened until :data:`MIN_LABELLED_INK` of the ink is.

    Raises:
        ValueError: if nothing was drawn.
    """
    config = config or PenConfig()
    noise = np.random.default_rng(rng.getrandbits(64))
    px = font_px * SCALE
    step = px * rng.uniform(*config.line_spacing)
    direction = "ttb" if vertical else "ltr"
    margin = round(px * (config.arrow_length[1] + 1.5 if arrow else 1.5))
    along = px * (1.15 * max(len(line) for line in lines) + stagger + 1.2 * heart)
    across = step * len(lines) + px * config.drift
    size = (round(across), round(along)) if vertical else (round(along), round(across))
    canvas = np.zeros((size[1] + 2 * margin, size[0] + 2 * margin), np.uint8)
    base = ImageFont.truetype(str(font_path), px)
    fonts = [base.font_variant(size=max(8, round(px * (1 + config.size_jitter * k / 2))))
             for k in (-2, -1, 0, 1, 2)]
    pen = max(2, round(px * rng.uniform(0.05, 0.09)))
    along_at = across_at = 0.0
    for i, line in enumerate(lines):
        across_at = step * i
        along_at = px * rng.uniform(0, stagger)
        slope, phase = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
        for n, letter in enumerate(line):
            font = rng.choice(fonts)
            wander = px * config.drift / 2 * (slope * n / max(1, len(line) - 1)
                                              + 0.4 * math.sin(phase + n * 0.7))
            off = px * config.offset
            a, b = along_at + rng.uniform(-off, off), across_at + wander + rng.uniform(-off, off)
            x, y = (margin + size[0] - px - b, margin + a) if vertical else (margin + a, margin + b)
            _draw_letter(canvas, letter, font, x, y,
                         rng.uniform(-config.tilt_deg, config.tilt_deg), direction)
            along_at += px if vertical else font.getlength(letter)
    if not canvas.any():
        raise ValueError("Nothing was drawn (font lacks every character?)")
    if heart:
        a, b = along_at + px * 0.6, across_at + px * 0.5
        center = (margin + size[0] - b, margin + a) if vertical else (margin + a, margin + b)
        draw_heart(canvas, center, px * rng.uniform(0.5, 0.9), pen, rng)
    if arrow:
        _arrow_beside(canvas, px, pen, rng, config)
    canvas = _crop(canvas, pad=round(px * 0.3) + SCALE)
    shift = px * config.warp
    ys, xs = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]].astype(np.float32)
    ink = cv2.remap(canvas, xs + shift * _smooth_noise(canvas.shape, px * 0.45, noise),
                    ys + shift * _smooth_noise(canvas.shape, px * 0.45, noise),
                    cv2.INTER_LINEAR).astype(np.float32) / 255
    ink = _uneven_stroke(ink, px * 0.6, config.weight_px * SCALE, noise)
    if rotation:
        tilted = Image.fromarray((ink * 255).astype(np.uint8)).rotate(
            rotation, resample=Image.BILINEAR, expand=True)
        ink = np.asarray(tilted, dtype=np.float32) / 255
    small = _shrink(ink)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(2 * SCALE):
        if labelled_ink(small) >= MIN_LABELLED_INK:
            break
        ink = cv2.dilate(ink, kernel)
        small = _shrink(ink)
    return _crop(small, threshold=0.02)


def _arrow_beside(canvas: np.ndarray, px: int, pen: int, rng: random.Random,
                  config: PenConfig) -> None:
    ys, xs = np.nonzero(canvas)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = rng.choice(((-1, 0), (1, 0), (0, -1), (0, 1)))
    if side[0]:
        start = (x0 if side[0] < 0 else x1, rng.uniform(y0, y1))
    else:
        start = (rng.uniform(x0, x1), y0 if side[1] < 0 else y1)
    start = (start[0] + side[0] * px * 0.3, start[1] + side[1] * px * 0.3)
    angle = math.atan2(side[1], side[0]) + rng.uniform(-0.7, 0.7)
    length = px * rng.uniform(*config.arrow_length)
    draw_arrow(canvas, start, (start[0] + length * math.cos(angle),
                               start[1] + length * math.sin(angle)), pen, rng)


def _crop(ink: np.ndarray, *, threshold: float = 0, pad: int = 0) -> np.ndarray:
    ys, xs = np.nonzero(ink > threshold)
    return np.pad(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1], pad)
