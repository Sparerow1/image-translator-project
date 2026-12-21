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
- **Stray:** erased pixels more than ``GROW_PX`` from any labelled text and
  outside every labelled box (drawing erased by mistake).

It replaces the one-off det-v1/det-v2 vs CTD comparison scripts (same
definitions), so later checkpoints are judged the same way.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from ..dataset.automask import IGNORE, TEXT
from ..dataset.export import PageRecord, read_gray
from ..train.hints import DARK_INK
from .scores import match_boxes, split_records

logger = logging.getLogger(__name__)

GROW_PX = 6
"""Erase-area growth assumed (the app's restorer grows its mask 6-8 px)."""
LABEL_PAD = 4
"""Labelled boxes are grown this much when collecting their ink."""

COUNT_KEYS = ("ink", "left_outside", "left_inside", "stray", "pred", "true", "hits")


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


def page_counts(gray: np.ndarray, truth: np.ndarray, label_boxes: np.ndarray,
                boxes: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    """Erase counts for one page (see the module docstring).

    Args:
        gray: The page.
        truth: Its label mask (``TEXT`` / ``IGNORE`` / background).
        label_boxes: ``(K, 4)`` labelled boxes.
        boxes: ``(N, 4)`` predicted boxes, most confident first.
        mask: Page-sized predicted text mask, non-zero = text.

    Returns:
        Pixel counts ``ink``, ``left_outside``, ``left_inside``, ``stray`` and
        box counts ``pred``, ``true``, ``hits`` (IoU 0.5 matches).
    """
    label_boxes = np.asarray(label_boxes, np.float32).reshape(-1, 4)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    shape = truth.shape
    ink = (truth == TEXT) & (gray <= DARK_INK) & _union(label_boxes, shape, LABEL_PAD)
    erased = app_erase_mask(shape, boxes, mask)
    left = ink & (_distance(erased) > GROW_PX)
    in_box = _union(boxes, shape)
    labelled = (truth == TEXT) | (truth == IGNORE)
    stray = erased & (_distance(labelled) > GROW_PX) & ~_union(label_boxes, shape)
    return {"ink": int(ink.sum()), "left_outside": int((left & ~in_box).sum()),
            "left_inside": int((left & in_box).sum()), "stray": int(stray.sum()),
            "pred": len(boxes), "true": len(label_boxes), "hits": match_boxes(boxes, label_boxes)}


def summarize(counts: Iterable[dict[str, int]]) -> dict[str, float | int]:
    """Totals over pages: ink left (%), its split, stray px per page, boxes."""
    total = dict.fromkeys(COUNT_KEYS, 0)
    pages = 0
    for page in counts:
        pages += 1
        for key in COUNT_KEYS:
            total[key] += page[key]
    ink = max(1, total["ink"])
    return {
        "pages": pages,
        "ink_left_pct": round(100 * (total["left_outside"] + total["left_inside"]) / ink, 3),
        "left_outside_box_pct": round(100 * total["left_outside"] / ink, 3),
        "left_inside_box_pct": round(100 * total["left_inside"] / ink, 3),
        "stray_px_per_page": round(total["stray"] / max(1, pages), 1),
        "boxes": total["pred"],
        "box_precision": round(total["hits"] / max(1, total["pred"]), 4),
        "box_recall": round(total["hits"] / max(1, total["true"]), 4),
    }


_WORKER: dict = {}


def _init_worker(base_dir: Path) -> None:
    cv2.setNumThreads(1)
    _WORKER["base_dir"] = base_dir


def _score(item: tuple[PageRecord, np.ndarray, np.ndarray]) -> dict[str, int]:
    record, boxes, mask = item
    base = _WORKER["base_dir"]
    return page_counts(read_gray(base / record.image), read_gray(base / record.mask),
                       np.asarray(record.boxes, np.float32).reshape(-1, 4), boxes, mask)


def erase_check(checkpoint: Path, data_dir: Path, split: str = "val", *,
                box_threshold: float = 0.3, mask_threshold: float = 0.5,
                limit: int | None = None, device: str = "cpu",
                workers: int = 1) -> dict[str, float | int]:
    """Run ``checkpoint`` over a split and score the app's erase step.

    Pages are predicted one at a time in this process (``device``) and
    scored in ``workers`` spawned processes; the result does not depend on
    ``workers``.

    Returns:
        :func:`summarize` of all pages, plus the settings used.
    """
    from ..model.inference import predict
    from ..train.loop import load_model

    base, records = split_records(Path(data_dir), split, limit)
    model = load_model(checkpoint, device)

    def predictions() -> Iterator[tuple[PageRecord, np.ndarray, np.ndarray]]:
        for record in records:
            found = predict(model, read_gray(base / record.image),
                            score_threshold=box_threshold, device=device)
            yield record, found.boxes, (found.mask > mask_threshold).astype(np.uint8)

    counts = []
    if workers > 1:
        import multiprocessing

        names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        saved = {name: os.environ.get(name) for name in names}
        for name in names:
            os.environ.setdefault(name, "1")
        try:
            with multiprocessing.get_context("spawn").Pool(workers, _init_worker,
                                                            (base,)) as pool:
                for n, page in enumerate(pool.imap(_score, predictions(), chunksize=2), 1):
                    counts.append(page)
                    if n % 500 == 0:
                        logger.info("Erase check: %d / %d pages", n, len(records))
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    else:
        _init_worker(base)
        counts = [_score(item) for item in predictions()]
    return {**summarize(counts), "split": split, "box_threshold": box_threshold,
            "mask_threshold": mask_threshold}
