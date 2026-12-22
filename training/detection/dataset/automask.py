"""Automatic letter masks from Manga109 text boxes (D10).

Manga109 boxes say where a text block is, not which pixels are letters
(the median box is ~15% ink). For each box this module:

1. splits the box's pixels into ink and paper with Otsu's threshold, trying
   both dark-on-light and light-on-dark text;
2. drops ink shapes that *continue outside* the box (bubble borders, art)
   while keeping letters that only touch the box edge — Manga109 boxes are
   drawn tightly, so letters often touch them;
3. checks the result: the paper must be bright (or dark, for inverted
   text) and even, and the ink share plausible.

Boxes that pass give their mask. Boxes that fail are marked *ignore*: the
mask loss skips their pixels, while the box head still trains on them.

Mask values: :data:`TEXT` (255), :data:`BACKGROUND` (0), :data:`IGNORE` (128).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from .manga109 import Box

TEXT = 255
BACKGROUND = 0
IGNORE = 128

_RING = np.ones((3, 3), dtype=np.uint8)


class MaskStatus(str, Enum):
    """Outcome of the quality check for one box."""

    PASS = "pass"
    FAIL = "fail"


@dataclass(frozen=True, slots=True)
class AutoMaskConfig:
    """Tunables for :func:`box_mask`."""

    pad_px: int = 10
    """Extra ring around the box used to see whether a shape continues outside."""
    outside_px: int = 6
    """A shape reaching this far outside the box is a border/art, not a letter."""
    paper_min_mean: float = 215.0
    """Light paper must be at least this bright (dark paper: at most 255 - this)."""
    paper_max_std: float = 25.0
    min_ink_fraction: float = 0.02
    max_ink_fraction: float = 0.6
    max_shape_fraction: float = 0.5
    """A single shape covering more of the box than this is a fill, not a letter."""
    tiny_px: int = 12
    """Shapes smaller than this are dots (dakuten, punctuation or screentone)."""
    max_dots: int = 40
    """More dots than this in one box means screentone or texture, not text."""
    max_dropped_fraction: float = 0.08
    """More of the box than this under shapes crossing its edge means art behind text."""
    ring_px: int = 2
    """Pixels next to any dark shape are left out of the paper check."""
    min_box_px: int = 64
    """Boxes with less area than this are too small to check: always fail."""


@dataclass(frozen=True, slots=True)
class BoxMask:
    """Letter mask for one box.

    ``mask`` covers ``region`` (the box grown by ``pad_px``, clipped to the
    page) with values ``TEXT``/``BACKGROUND``.
    """

    region: Box
    mask: np.ndarray
    status: MaskStatus
    reason: str
    inverted: bool = False


def _polarity_mask(crop: np.ndarray, inner: tuple[slice, slice],
                   inverted: bool) -> tuple[np.ndarray, float]:
    """Threshold ``crop`` using Otsu computed on the box pixels only.

    Returns the ink mask (bool, whole crop) and the threshold.
    """
    box_pixels = crop[inner]
    threshold, _ = cv2.threshold(box_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = crop > threshold if inverted else crop <= threshold
    return ink, float(threshold)


@dataclass(frozen=True, slots=True)
class _Shapes:
    """Dark shapes of one polarity, sorted into kept letters and the rest."""

    kept: np.ndarray
    """Shapes that look like letters (bool, whole crop)."""
    any_shape: np.ndarray
    """Every dark shape, kept or dropped (bool, whole crop)."""
    dot_count: int
    """Kept shapes smaller than ``tiny_px``: punctuation, dakuten or screentone."""
    dropped_fraction: float
    """Share of the box covered by dropped shapes (borders, art crossing the box)."""


def _sort_shapes(ink: np.ndarray, inner: tuple[slice, slice],
                 config: AutoMaskConfig) -> _Shapes:
    """Split ``ink`` into letter-like shapes and shapes to drop.

    A shape is dropped if it reaches ``outside_px`` beyond the box (bubble
    border, art) or covers more than ``max_shape_fraction`` of the box (a
    fill). Shapes entirely outside the box belong to something else.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    rows, cols = inner
    top, bottom = rows.start, rows.stop
    left, right = cols.start, cols.stop
    box_area = (bottom - top) * (right - left)
    inside_labels = set(np.unique(labels[inner]).tolist())
    keep = np.zeros(count, dtype=bool)
    dots = 0
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if label not in inside_labels:
            continue
        beyond = max(top - y, left - x, (y + h) - bottom, (x + w) - right)
        if beyond >= config.outside_px or area > config.max_shape_fraction * box_area:
            continue
        keep[label] = True
        dots += int(area < config.tiny_px)
    in_box = labels[inner]
    dropped = (in_box > 0) & ~keep[in_box]
    return _Shapes(keep[labels], labels > 0, dots, float(dropped.mean()))


def box_mask(gray: np.ndarray, box: Box,
             config: AutoMaskConfig | None = None) -> BoxMask:
    """Build the letter mask for one box of a grayscale page.

    Args:
        gray: the page, ``uint8`` grayscale, shape ``(H, W)``.
        box: the text box in page coordinates.
        config: tunables; defaults to :class:`AutoMaskConfig`.

    Returns:
        A :class:`BoxMask`. On ``FAIL`` the mask still holds the best guess
        (useful as a draft for hand correction), but training must ignore it.
    """
    config = config or AutoMaskConfig()
    height, width = gray.shape
    region = Box(max(0, box.x0 - config.pad_px), max(0, box.y0 - config.pad_px),
                 min(width, box.x1 + config.pad_px), min(height, box.y1 + config.pad_px))
    crop = gray[region.y0:region.y1, region.x0:region.x1]
    inner = (slice(box.y0 - region.y0, box.y1 - region.y0),
             slice(box.x0 - region.x0, box.x1 - region.x0))
    empty = np.zeros(crop.shape, dtype=np.uint8)
    if box.area < config.min_box_px:
        return BoxMask(region, empty, MaskStatus.FAIL, "box too small")

    best: BoxMask | None = None
    for inverted in (False, True):
        raw_ink, _ = _polarity_mask(crop, inner, inverted)
        shapes = _sort_shapes(raw_ink, inner, config)
        ink = shapes.kept
        # Paper = the box minus every dark shape (kept letters and dropped
        # borders) and a thin ring around them: anti-aliased stroke edges are
        # grey and would make plain paper look uneven.
        near_ink = cv2.dilate(shapes.any_shape.astype(np.uint8), _RING,
                              iterations=config.ring_px) > 0
        paper = crop[inner][~near_ink[inner]]
        ink_fraction = float(ink[inner].mean())
        mask = np.where(ink, TEXT, BACKGROUND).astype(np.uint8)
        reason = _check(paper, ink_fraction, inverted, config)
        if not reason and shapes.dot_count > config.max_dots:
            reason = f"many dots, likely screentone ({shapes.dot_count})"
        if not reason and shapes.dropped_fraction > config.max_dropped_fraction:
            reason = f"art behind text ({shapes.dropped_fraction:.2f} of box)"
        candidate = BoxMask(region, mask, MaskStatus.FAIL if reason else MaskStatus.PASS,
                            reason or "ok", inverted)
        if candidate.status is MaskStatus.PASS:
            return candidate
        if best is None:
            best = candidate  # dark-on-light draft is the usual case
    assert best is not None
    return best


def polarity_letters(gray: np.ndarray, box: Box, inverted: bool,
                     config: AutoMaskConfig | None = None) -> tuple[Box, np.ndarray]:
    """Letter-like shapes of one polarity in ``box``, with no quality check.

    The same thresholding and shape sorting as :func:`box_mask`, but for the
    polarity asked for: dark shapes (``inverted=False``) or light shapes
    (``inverted=True``). Used to draft hand-checked masks, e.g. both
    polarities together for letters with a contrasting outline.

    Returns:
        ``(region, kept)``: the box grown by ``config.pad_px`` (clipped to the
        page) and a bool mask of the kept shapes over that region.
    """
    config = config or AutoMaskConfig()
    height, width = gray.shape
    region = Box(max(0, box.x0 - config.pad_px), max(0, box.y0 - config.pad_px),
                 min(width, box.x1 + config.pad_px), min(height, box.y1 + config.pad_px))
    crop = gray[region.y0:region.y1, region.x0:region.x1]
    inner = (slice(box.y0 - region.y0, box.y1 - region.y0),
             slice(box.x0 - region.x0, box.x1 - region.x0))
    if box.area < config.min_box_px:
        return region, np.zeros(crop.shape, dtype=bool)
    raw_ink, _ = _polarity_mask(crop, inner, inverted)
    return region, _sort_shapes(raw_ink, inner, config).kept


def _check(paper: np.ndarray, ink_fraction: float, inverted: bool,
           config: AutoMaskConfig) -> str:
    """Return why the mask fails the quality check, or ``""`` if it passes."""
    if paper.size == 0:
        return "no paper"
    mean, std = float(paper.mean()), float(paper.std())
    bright_enough = (mean <= 255 - config.paper_min_mean) if inverted \
        else (mean >= config.paper_min_mean)
    if not bright_enough:
        return f"paper not {'dark' if inverted else 'light'} (mean {mean:.0f})"
    if std > config.paper_max_std:
        return f"paper uneven (std {std:.0f})"
    if not config.min_ink_fraction <= ink_fraction <= config.max_ink_fraction:
        return f"ink share {ink_fraction:.2f} out of range"
    return ""


def page_mask(gray: np.ndarray, boxes: list[Box], ignore: list[Box] | None = None,
              config: AutoMaskConfig | None = None, *,
              keep_failed: bool = False) -> tuple[np.ndarray, list[BoxMask]]:
    """Build the full-page training mask.

    Pixels outside every box are ``BACKGROUND``. A passing box writes its
    letters as ``TEXT`` (letters may stick a few pixels out of the box). A
    failing box, and every ``ignore`` region, is filled with ``IGNORE``
    unless ``keep_failed`` is set, in which case failing boxes write their
    best-guess letters too (drafts for the hand-checked test set).

    ``TEXT`` always wins over ``IGNORE``, and ``IGNORE`` over
    ``BACKGROUND``, where regions overlap.

    Returns:
        ``(mask, per_box_results)`` with ``mask`` shaped like ``gray``.
    """
    mask = np.full(gray.shape, BACKGROUND, dtype=np.uint8)
    results = [box_mask(gray, box, config) for box in boxes]
    for box in ignore or []:
        mask[box.y0:box.y1, box.x0:box.x1] = IGNORE
    for box, result in zip(boxes, results, strict=True):
        if result.status is MaskStatus.FAIL and not keep_failed:
            mask[box.y0:box.y1, box.x0:box.x1] = np.maximum(
                mask[box.y0:box.y1, box.x0:box.x1], IGNORE)
    for result in results:
        if result.status is MaskStatus.PASS or keep_failed:
            region = mask[result.region.y0:result.region.y1,
                          result.region.x0:result.region.x1]
            np.maximum(region, result.mask, out=region)
    return mask, results
