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


# A background pixel "clashes" with the text when its luminance is this close
# to the ink's; past CLASH_FRACTION of such pixels the text gets a halo.
CLASH_LUMINANCE = 96
CLASH_FRACTION = 0.08


def contrast_color(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """White for dark text, black for light text: the color of its halo."""
    return (0, 0, 0) if _luminance(rgb) > 128 else (255, 255, 255)


def background_clashes(background: Image, text_color: tuple[int, int, int]) -> bool:
    """True if ``text_color`` would be hard to read on ``background``.

    ``background`` is the restored (text-erased) area the translation is drawn
    on. A plain bubble is almost all one tone far from the ink; art,
    screentone or a dark panel has many pixels close to the ink's tone.
    """
    import numpy as np

    arr = np.asarray(background.convert("RGB"), dtype=np.float32).reshape(-1, 3)
    if not arr.size:
        return False
    lum = arr[:, 0] * 0.299 + arr[:, 1] * 0.587 + arr[:, 2] * 0.114
    clash = np.abs(lum - _luminance(text_color)) < CLASH_LUMINANCE
    return float(clash.mean()) > CLASH_FRACTION


def analyze_region(crop: Image, orientation: Orientation,
                   background: Image | None = None) -> StyleProfile:
    """Estimate text color and outline from a region crop.

    Heuristic: the minority of dark-vs-light pixels is assumed to be ink; the
    majority is the bubble background.

    Args:
        crop: The region in the original page (with its text).
        orientation: The region's orientation, copied into the profile.
        background: The same region after restoration. When given, the text
            gets an outline only if this background would make it hard to
            read (:func:`background_clashes`). Without it, an outline is
            inferred when very dark and very light pixels coexist with ink.

    Returns:
        The style profile. Its outline color always contrasts with the text
        color, so an outline is a readable halo, never a thicker stroke.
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
    if background is not None:
        has_outline = background_clashes(background, text_color)  # type: ignore[arg-type]
    else:
        has_outline = bool(dark_mask.any() and light_mask.any()
                           and 0.02 < ink_frac < 0.45)
    outline_color = contrast_color(text_color) if has_outline else None  # type: ignore[arg-type]
    is_bold = ink_frac > 0.22

    return StyleProfile(
        orientation=orientation,
        text_color=text_color,  # type: ignore[arg-type]
        outline_color=outline_color,
        has_outline=has_outline,
        is_bold=is_bold,
    )
