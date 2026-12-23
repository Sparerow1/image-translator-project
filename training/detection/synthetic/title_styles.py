"""Title letters with two borders, two tones, a fade or a block shadow (D10, det-v4).

Covers and chapter titles rarely use plain letters. The styles here have up
to three layers, drawn from the outside in: an *outer* border (or shadow), an
*inner* rim and the letters themselves, whose grey may change across a letter.
All of it is part of the letter, so all of it is labelled.

- ``double_rim``: two borders in opposite tones;
- ``split``: two borders, the letters half light and half dark;
- ``gradient``: one border, the letters fade from light to dark;
- ``shadow``: a solid block shadow going down or up to one side, sometimes
  with an inner rim.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

TITLE_STYLES = ("double_rim", "split", "gradient", "shadow")
MIN_TITLE_PX = 40
"""Smaller letters can't show these layers; they are drawn ``outlined``."""


@dataclass(frozen=True, slots=True)
class TitleLook:
    """The layers of one title block, chosen by :func:`choose_look`."""

    outer_px: int
    """How far the outer border reaches from the letter."""
    outer_value: int
    fill: tuple[int, int]
    """Grey of the letters at the start and at the end of each letter or line."""
    sharp: bool = False
    """The two greys meet at a hard edge instead of fading."""
    inner_px: int = 0
    """How far the inner rim reaches (0: none)."""
    inner_value: int = 0
    shadow: tuple[int, int] = (0, 0)
    """``(dx, dy)`` of the block shadow, always at 45 degrees."""

    @property
    def reach_px(self) -> int:
        """How far anything is drawn from the letter."""
        return self.outer_px + abs(self.shadow[0])


def choose_look(style: str, font_px: int, rng: random.Random,
                dark_outside: bool | None = None) -> TitleLook:
    """Pick widths and greys for one block of ``style``.

    Neighbouring layers, and the two halves of ``split``, always differ by at
    least 60 grey levels, so each can be seen.

    Args:
        dark_outside: Whether the outer border is black (else white); by
            default random, mostly black.

    Raises:
        ValueError: for a style not in :data:`TITLE_STYLES`.
    """
    if style not in TITLE_STYLES:
        raise ValueError(f"Not a title style: {style}")
    if dark_outside is None:
        dark_outside = rng.random() < 0.7
    black, white = rng.randint(0, 30), rng.randint(235, 255)
    outside, opposite = (black, white) if dark_outside else (white, black)
    # The grey is nearer to the outer border, so it stands out from the rim.
    grey = rng.randint(90, 160) if dark_outside else rng.randint(100, 175)
    inner_px = max(2, round(font_px * rng.uniform(0.03, 0.07)))
    border_px = max(2, round(font_px * rng.uniform(0.03, 0.08)))
    if style == "double_rim":
        value = outside if rng.random() < 0.5 else grey
        return TitleLook(inner_px + border_px, outside, (value, value),
                         inner_px=inner_px, inner_value=opposite)
    if style == "split":
        pair = (outside, grey) if rng.random() < 0.5 else (grey, outside)
        return TitleLook(inner_px + border_px, outside, pair, sharp=True,
                         inner_px=inner_px, inner_value=opposite)
    if style == "gradient":
        near = rng.randint(90, 130) if dark_outside else rng.randint(130, 170)
        pair = (opposite, near) if rng.random() < 0.7 else (near, opposite)
        return TitleLook(border_px, outside, pair)
    depth = max(3, round(font_px * rng.uniform(0.07, 0.18)))
    shadow = (depth if rng.random() < 0.7 else -depth, depth if rng.random() < 0.85 else -depth)
    if rng.random() < 0.35:
        return TitleLook(inner_px + 2, outside, (outside, outside), inner_px=inner_px,
                         inner_value=opposite, shadow=shadow)
    return TitleLook(max(2, border_px // 2), outside, (opposite, opposite), shadow=shadow)


def cast_shadow(layer: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """``layer`` smeared along the 45-degree ``shift`` ``(dx, dy)``: a solid block shadow.

    Raises:
        ValueError: if the shift is not at 45 degrees.
    """
    dx, dy = shift
    if abs(dx) != abs(dy):
        raise ValueError(f"Not a 45-degree shift: {shift}")
    depth = abs(dx)
    if depth == 0:
        return layer
    kernel = np.eye(depth + 1, dtype=np.uint8)
    if (dx > 0) != (dy > 0):
        kernel = np.ascontiguousarray(kernel[:, ::-1])
    # A diagonal of 1-px steps leaves pinholes between diagonal neighbours.
    kernel[:, 1:] |= kernel[:, :-1].copy()
    anchor = (depth if dx > 0 else 0, depth if dy > 0 else 0)
    return cv2.dilate(layer, kernel, anchor=anchor)


def ramp(length: int, start: float, end: float, fill: tuple[int, int],
         sharp: bool) -> np.ndarray:
    """Greys along ``length`` pixels: ``fill[0]`` up to ``start``, ``fill[1]`` from ``end``.

    In between they fade, or with ``sharp`` switch in the middle.
    """
    t = np.clip((np.arange(length) - start) / max(1.0, end - start), 0.0, 1.0)
    if sharp:
        t = (t >= 0.5).astype(np.float64)
    return (fill[0] + (fill[1] - fill[0]) * t).astype(np.float32)
