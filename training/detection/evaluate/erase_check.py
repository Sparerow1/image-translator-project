"""Erase check: how clean the app's erase step is with a detector checkpoint (D10).

The app erases text with the detector's boxes and mask: only mask pixels
inside a box are erased, a box with no mask ink is erased whole
(:func:`image_translator.pipeline.cropper.build_restoration_mask`), and the
restorer grows that area by a few pixels. This module scores labelled pages
the way a reader would judge the result:

- **Ink left:** dark labelled text (``TEXT`` pixels at most ``DARK_INK``,
  inside a labelled box) more than ``GROW_PX`` from the erase area. It is
  split into ink outside every predicted box (a block the detector never
  found) and ink inside a box (the mask missed it).
- **Text left:** the same for every painted letter pixel, whatever its grey
  level. Ink left can't see white letters or the light bodies of outlined
  letters; this can, so use it on the hard-case set.
- **Stray:** erased pixels more than ``GROW_PX`` from any labelled text and
  outside every labelled box (drawing erased by mistake).

It replaces the one-off det-v1/det-v2 vs CTD comparison scripts (same
definitions), so later checkpoints are judged the same way. CTD itself
(the app's default detector) can be scored the same way.

**Partial-mask rule (experiment, not in the app):** when a box's mask
covers less than a share ``ratio`` of the box's dark pixels (pixels at most
``dark_level``), the app would erase all of them, not just the mask. Big
titles where the mask finds only part of the letters are the target.
Several rule settings are scored from one prediction per page
(:func:`fill_partial_masks`, :class:`Rule`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..dataset.automask import IGNORE, TEXT
from ..dataset.export import PageRecord, read_gray
from ..train.hints import DARK_INK, PageHint, base_page_id, paint_ignore
from .pool import score_in_pool
from .scores import box_iou, match_boxes, split_records

GROW_PX = 6
"""Erase-area growth assumed (the app's restorer grows its mask 6-8 px)."""
LABEL_PAD = 4
"""Labelled boxes are grown this much when collecting their ink."""

NEAR_PX = 2
"""Dark pixels this close to the mask count as covered by it (partial-mask rule)."""

COUNT_KEYS = ("ink", "left_outside", "left_inside", "text", "text_left_outside",
              "text_left_inside", "stray", "pred", "true", "hits")


@dataclass(frozen=True)
class Rule:
    """One setting of the partial-mask rule; ``ratio`` 0 turns it off.

    Attributes:
        ratio: Fill a box's dark pixels when the mask covers less than this
            share of them (0-1).
        dark_level: Grey level at or below which a pixel counts as dark.
    """

    ratio: float = 0.0
    dark_level: int = DARK_INK

    @property
    def name(self) -> str:
        """``off``, or e.g. ``ratio0.5-dark170``."""
        return "off" if self.ratio <= 0 else f"ratio{self.ratio:g}-dark{self.dark_level}"


OFF = Rule()


def rules_for(ratios: Sequence[float], dark_levels: Sequence[int]) -> list[Rule]:
    """Every ``ratio`` x ``dark_level`` setting, in order; ratio 0 gives one ``off``."""
    out: list[Rule] = []
    for ratio in ratios:
        for rule in ([OFF] if ratio <= 0 else [Rule(ratio, level) for level in dark_levels]):
            if rule not in out:
                out.append(rule)
    return out or [OFF]


def _union(boxes: Iterable[Iterable[float]], shape: tuple[int, int], pad: int = 0) -> np.ndarray:
    out = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        out[max(0, int(y0) - pad):int(np.ceil(y1)) + pad,
            max(0, int(x0) - pad):int(np.ceil(x1)) + pad] = True
    return out


def _distance(area: np.ndarray) -> np.ndarray:
    """Distance of every pixel to ``area`` (huge when ``area`` is empty)."""
    if not area.any():
        return np.full(area.shape, 1e9, np.float32)
    return cv2.distanceTransform((~area).astype(np.uint8), cv2.DIST_L2, 5)


def app_erase_mask(shape: tuple[int, int], boxes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The area the app would erase (before its restorer grows it), as bool.

    Args:
        shape: Page ``(height, width)``.
        boxes: ``(N, 4)`` predicted boxes ``x0, y0, x1, y1``.
        mask: Page-sized text mask, non-zero = text.
    """
    from PIL import Image

    from image_translator.models.geometry import BBox
    from image_translator.models.regions import TextRegion
    from image_translator.pipeline.cropper import build_restoration_mask

    regions = [TextRegion(id=i, bbox=BBox(float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
               for i, (x0, y0, x1, y1) in enumerate(np.asarray(boxes).reshape(-1, 4))
               if x1 > x0 and y1 > y0]
    page = Image.new("L", (shape[1], shape[0]))
    text = (np.asarray(mask) > 0).astype(np.uint8) * 255
    return np.asarray(build_restoration_mask(page, regions, text)) > 0


def fill_partial_masks(gray: np.ndarray, boxes: np.ndarray, mask: np.ndarray,
                       rule: Rule) -> np.ndarray:
    """Apply the partial-mask rule: the text mask the app would then use.

    For each box whose mask ink would be used by the app (at least its
    ``MIN_MASK_PIXELS``), count the box's dark pixels and how many lie
    within ``NEAR_PX`` of the mask. If that share is below ``rule.ratio``,
    every dark pixel in the box is added to the mask. Boxes the app erases
    whole anyway (too little mask ink) are left alone. Each box is judged on
    the original mask, so the order of boxes doesn't matter. Box edges
    follow :func:`~image_translator.pipeline.cropper.build_restoration_mask`.

    Args:
        gray: The page.
        boxes: ``(N, 4)`` predicted boxes ``x0, y0, x1, y1``.
        mask: Page-sized text mask, non-zero = text.
        rule: The setting; ``ratio`` 0 returns the mask unchanged (as 0/1).

    Returns:
        A ``uint8`` 0/1 mask the size of ``mask``.
    """
    from image_translator.pipeline.cropper import MIN_MASK_PIXELS

    source = (np.asarray(mask) > 0).astype(np.uint8)
    out = source.copy()
    if rule.ratio <= 0:
        return out
    height, width = source.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR_PX + 1,) * 2)
    for x0, y0, x1, y1 in np.asarray(boxes, np.float32).reshape(-1, 4):
        left, top = max(0, int(round(x0))), max(0, int(round(y0)))
        right, bottom = min(width, int(round(x1)) + 1), min(height, int(round(y1)) + 1)
        if left >= right or top >= bottom:
            continue
        ink = source[top:bottom, left:right]
        if np.count_nonzero(ink) < MIN_MASK_PIXELS:
            continue
        dark = gray[top:bottom, left:right] <= rule.dark_level
        total = np.count_nonzero(dark)
        if total and np.count_nonzero(dark & (cv2.dilate(ink, kernel) > 0)) < rule.ratio * total:
            out[top:bottom, left:right][dark] = 1
    return out


def page_counts(gray: np.ndarray, truth: np.ndarray, label_boxes: np.ndarray,
                boxes: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    """Erase counts for one page, rule off (see the module docstring).

    Args:
        gray: The page.
        truth: Its label mask (``TEXT`` / ``IGNORE`` / background).
        label_boxes: ``(K, 4)`` labelled boxes.
        boxes: ``(N, 4)`` predicted boxes, most confident first.
        mask: Page-sized predicted text mask, non-zero = text.

    Returns:
        Pixel counts ``ink``, ``left_outside``, ``left_inside`` (dark letter
        pixels), ``text``, ``text_left_outside``, ``text_left_inside`` (all
        letter pixels) and ``stray``, and box counts ``pred``, ``true``, ``hits`` (IoU 0.5 matches).
    """
    return page_counts_for_rules(gray, truth, label_boxes, boxes, mask, [OFF])[0]


def page_counts_for_rules(gray: np.ndarray, truth: np.ndarray, label_boxes: np.ndarray,
                          boxes: np.ndarray, mask: np.ndarray,
                          rules: Sequence[Rule]) -> list[dict[str, int]]:
    """:func:`page_counts` once per partial-mask rule setting, in order."""
    label_boxes = np.asarray(label_boxes, np.float32).reshape(-1, 4)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    shape = truth.shape
    text = (truth == TEXT) & _union(label_boxes, shape, LABEL_PAD)
    ink = text & (gray <= DARK_INK)
    in_box = _union(boxes, shape)
    labelled = (truth == TEXT) | (truth == IGNORE)
    far_from_labels = (_distance(labelled) > GROW_PX) & ~_union(label_boxes, shape)
    boxed = {"ink": int(ink.sum()), "text": int(text.sum()), "pred": len(boxes),
             "true": len(label_boxes), "hits": match_boxes(boxes, label_boxes)}
    out = []
    for rule in rules:
        erased = app_erase_mask(shape, boxes, fill_partial_masks(gray, boxes, mask, rule))
        text_left = text & (_distance(erased) > GROW_PX)
        left = ink & text_left
        out.append({"ink": boxed["ink"], "left_outside": int((left & ~in_box).sum()),
                    "left_inside": int((left & in_box).sum()),
                    "text": boxed["text"],
                    "text_left_outside": int((text_left & ~in_box).sum()),
                    "text_left_inside": int((text_left & in_box).sum()),
                    "stray": int((erased & far_from_labels).sum()),
                    "pred": boxed["pred"], "true": boxed["true"], "hits": boxed["hits"]})
    return out


def summarize(counts: Iterable[dict[str, int]]) -> dict[str, float | int]:
    """Totals over pages: ink and text left (%), their splits, stray px per page, boxes."""
    total = dict.fromkeys(COUNT_KEYS, 0)
    pages = 0
    for page in counts:
        pages += 1
        for key in COUNT_KEYS:
            total[key] += page[key]
    ink, text = max(1, total["ink"]), max(1, total["text"])
    return {
        "pages": pages,
        "ink_left_pct": round(100 * (total["left_outside"] + total["left_inside"]) / ink, 3),
        "left_outside_box_pct": round(100 * total["left_outside"] / ink, 3),
        "left_inside_box_pct": round(100 * total["left_inside"] / ink, 3),
        "text_left_pct": round(
            100 * (total["text_left_outside"] + total["text_left_inside"]) / text, 3),
        "text_left_outside_box_pct": round(100 * total["text_left_outside"] / text, 3),
        "text_left_inside_box_pct": round(100 * total["text_left_inside"] / text, 3),
        "stray_px_per_page": round(total["stray"] / max(1, pages), 1),
        "boxes": total["pred"],
        "box_precision": round(total["hits"] / max(1, total["pred"]), 4),
        "box_recall": round(total["hits"] / max(1, total["true"]), 4),
    }


Predictor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""Page (grey) -> ``(boxes (N, 4) most confident first, page mask non-zero = text)``."""


def make_ctd():  # noqa: ANN201 - returns image_translator's CTDDetector
    """CTD at the app's default settings (weights download on first use)."""
    from image_translator.providers.detection import CTDDetector

    return CTDDetector()


def ctd_predictor() -> Predictor:
    """A :data:`Predictor` running CTD the way the app does (CPU, ``cv2.dnn``)."""
    from PIL import Image

    detector = make_ctd()

    def predict(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        regions, mask = detector.detect_with_mask(Image.fromarray(gray).convert("RGB"))
        regions = sorted(regions, key=lambda r: -(r.confidence or 0.0))
        boxes = np.array([[r.bbox.x, r.bbox.y, r.bbox.x2, r.bbox.y2] for r in regions],
                         np.float32).reshape(-1, 4)
        return boxes, mask

    return predict


_WORKER: dict = {}


def apply_hint(hints: dict[str, PageHint], record: PageRecord, truth: np.ndarray,
               label_boxes: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Excuse text that Manga109 never labelled, using the page's hint.

    Returns:
        The label mask with the hint's regions set to ``IGNORE`` (so erasing
        there is not stray), and one flag per predicted box: ``True`` if it
        matches no label (IoU 0.5) and lies mostly in those regions, so it
        shouldn't count as a wrong box.
    """
    hint = hints.get(base_page_id(record))
    excused = np.zeros(len(boxes), bool)
    if hint is None or not hint.ignore:
        return truth, excused
    regions = _union(hint.ignore, truth.shape)
    unmatched = ~(box_iou(boxes, label_boxes) >= 0.5).any(axis=1)
    for i in np.flatnonzero(unmatched):
        x0, y0, x1, y1 = (int(round(v)) for v in boxes[i])
        area = regions[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        excused[i] = area.size > 0 and area.mean() > 0.5
    return paint_ignore(truth, hint.ignore), excused


def _init_worker(base_dir: Path, rules: Sequence[Rule], ctd: bool = False,
                 hints: dict[str, PageHint] | None = None) -> None:
    cv2.setNumThreads(1)
    _WORKER.update(base_dir=base_dir, rules=list(rules), hints=hints or {},
                   predict=ctd_predictor() if ctd else None)


def _score(item: tuple[PageRecord, np.ndarray | None, np.ndarray | None]
           ) -> list[dict[str, int]]:
    record, boxes, mask = item
    base = _WORKER["base_dir"]
    gray = read_gray(base / record.image)
    if boxes is None:   # predicted here (CTD runs on CPU, one page per worker)
        boxes, mask = _WORKER["predict"](gray)
    labels = np.asarray(record.boxes, np.float32).reshape(-1, 4)
    truth, excused = apply_hint(_WORKER["hints"], record, read_gray(base / record.mask),
                                labels, boxes)
    pages = page_counts_for_rules(gray, truth, labels, boxes, mask, _WORKER["rules"])
    for page in pages:
        page["pred"] -= int(excused.sum())
    return pages


def erase_check(checkpoint: Path | None, data_dir: Path, split: str = "val", *,
                box_threshold: float = 0.3, mask_threshold: float = 0.5,
                limit: int | None = None, device: str = "cpu", workers: int = 1,
                rules: Sequence[Rule] = (OFF,),
                hints: dict[str, PageHint] | None = None) -> dict:
    """Run a detector over a split and score the app's erase step.

    With a ``checkpoint``, pages are predicted one at a time in this process
    (``device``); with ``checkpoint=None`` CTD is scored instead, at the
    app's settings, each worker running its own copy on CPU (the
    thresholds below then don't apply). Pages are scored in ``workers``
    spawned processes; the result does not depend on ``workers``.

    Args:
        rules: Partial-mask rule settings to score, from one prediction per
            page; the first one also fills the top-level numbers.
        hints: Page hints of the split: unlabelled text they name is excused
            (:func:`apply_hint`).

    Returns:
        :func:`summarize` of all pages for ``rules[0]``, the settings used,
        and ``variants``: one summary per rule (with its ``rule`` name,
        ``partial_ratio`` and ``dark_level``).
    """
    rules = list(rules) or [OFF]
    base, records = split_records(Path(data_dir), split, limit)
    ctd = checkpoint is None
    if ctd:
        # Run CTD once here first: it downloads its weights on first use, and
        # several workers downloading at once clash on the same temp file.
        ctd_predictor()(np.full((64, 64), 255, np.uint8))

    def predictions() -> Iterator[tuple[PageRecord, np.ndarray | None, np.ndarray | None]]:
        if ctd:
            yield from ((record, None, None) for record in records)
            return
        from ..model.inference import predict
        from ..train.loop import load_model

        model = load_model(checkpoint, device)
        for record in records:
            found = predict(model, read_gray(base / record.image),
                            score_threshold=box_threshold, device=device)
            yield record, found.boxes, (found.mask > mask_threshold).astype(np.uint8)

    counts = list(score_in_pool(_score, predictions(), workers=workers,
                                initializer=_init_worker, initargs=(base, rules, ctd, hints)))
    variants = [{"rule": rule.name, "partial_ratio": rule.ratio,
                 "dark_level": rule.dark_level,
                 **summarize(page[i] for page in counts)}
                for i, rule in enumerate(rules)]
    settings = ({"detector": "ctd"} if ctd else
                {"detector": "checkpoint", "box_threshold": box_threshold,
                 "mask_threshold": mask_threshold})
    return {**summarize(page[0] for page in counts), "split": split, "hints": bool(hints),
            **settings, "variants": variants}
