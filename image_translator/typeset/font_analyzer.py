"""Logic-based font/style analysis of a source text region.

Produces a :class:`StyleProfile` (orientation, dominant ink color, stroke
presence) used by the layout/render stages to approximate the original
lettering (``PLAN.md`` "High-fidelity typesetting"). Pure PIL/numpy — no model
weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..models.enums import Orientation

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StyleProfile:
    """Estimated visual style of a text region's lettering."""

    orientation: Orientation
    text_color: tuple[int, int, int]
    outline_color: tuple[int, int, int] | None
    has_outline: bool
    is_bold: bool


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def analyze_region(crop: Image, orientation: Orientation) -> StyleProfile:
    """Estimate text color and outline from a region crop.

    Heuristic: the minority of dark-vs-light pixels is assumed to be ink; the
    majority is the bubble background. An outline is inferred when both very
    dark and very light pixels coexist with ink.
    """
    import numpy as np

    arr = np.asarray(crop.convert("RGB"))
    flat = arr.reshape(-1, 3)
    lum = flat[:, 0] * 0.299 + flat[:, 1] * 0.587 + flat[:, 2] * 0.114
    dark_mask = lum < 96
    light_mask = lum > 160
    dark_frac = float(dark_mask.mean())

    if dark_frac <= 0.5:  # dark ink on light background (typical)
        ink_pixels = flat[dark_mask]
        bg_is_light = True
    else:  # light ink on dark background
        ink_pixels = flat[light_mask]
        bg_is_light = False

    if ink_pixels.size:
        text_color = tuple(int(v) for v in ink_pixels.mean(axis=0))
    else:
        text_color = (0, 0, 0)

    ink_frac = float(dark_mask.mean() if bg_is_light else light_mask.mean())
    has_outline = bool(dark_mask.any() and light_mask.any() and 0.02 < ink_frac < 0.45)
    outline_color = (255, 255, 255) if (has_outline and not bg_is_light) else (
        (0, 0, 0) if has_outline else None)
    is_bold = ink_frac > 0.22

    return StyleProfile(
        orientation=orientation,
        text_color=text_color,  # type: ignore[arg-type]
        outline_color=outline_color,
        has_outline=has_outline,
        is_bold=is_bold,
    )
