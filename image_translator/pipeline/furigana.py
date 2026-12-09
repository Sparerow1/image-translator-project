"""Furigana detection heuristics (Manga, vertical JP).

Furigana are smaller secondary vertical columns printed beside the main kanji
column. They must be stripped *before* OCR so readings are not duplicated in
the translation (``PLAN.md`` "Furigana handling"). This module is pure geometry
so the rule is unit-testable in isolation.

Defaults match ``PLAN.md`` model registry ``furigana_strip``:
``size_ratio_threshold=0.55``, ``x_offset_max_px=40``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models.geometry import BBox


@dataclass(frozen=True, slots=True)
class FuriganaConfig:
    """Tunables for the furigana column heuristic."""

    enabled: bool = True
    size_ratio_threshold: float = 0.55
    x_offset_max_px: float = 40.0


def is_furigana_column(main: BBox, candidate: BBox, config: FuriganaConfig) -> bool:
    """Whether ``candidate`` is a furigana column attached to ``main``.

    A candidate qualifies when it is a narrow column (width small relative to
    the main column) sitting just to the side of the main column within
    ``x_offset_max_px``. Vertical columns are taller than wide.
    """
    if not config.enabled:
        return False
    if candidate.width <= 0 or main.width <= 0:
        return False
    # Furigana columns are narrower than the main text column.
    if candidate.width / main.width > config.size_ratio_threshold:
        return False
    # Sit beside (not far from) the main column horizontally.
    horizontal_gap = min(
        abs(candidate.x - main.x2),
        abs(main.x - candidate.x2),
        abs(candidate.x - main.x),
    )
    if horizontal_gap > config.x_offset_max_px:
        return False
    # Vertically overlap the main column's span at least partially.
    overlap = min(main.y2, candidate.y2) - max(main.y, candidate.y)
    return overlap > 0


def partition_furigana(main: BBox, candidates: list[BBox],
                       config: FuriganaConfig) -> tuple[list[BBox], list[BBox]]:
    """Split ``candidates`` into ``(furigana, kept)`` relative to ``main``."""
    furigana: list[BBox] = []
    kept: list[BBox] = []
    for candidate in candidates:
        if is_furigana_column(main, candidate, config):
            furigana.append(candidate)
        else:
            kept.append(candidate)
    return furigana, kept
