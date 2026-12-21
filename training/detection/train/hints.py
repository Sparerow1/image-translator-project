"""Training hints from an earlier detector: unlabelled text and hard pages (D10).

Manga109 does not box every piece of text: handwritten asides, notes and
titles are often left out. The auto masks call everything outside a box
background, so training punished the model for marking that text and it
learned to ignore handwriting. A trained checkpoint (e.g. ``det-v1``) is run
over the training pages to fix that:

- **Ignore regions:** text blocks the checkpoint finds where Manga109 has no
  box become "don't know" for training (``IGNORE`` in the mask, no score
  loss for the box head, see :func:`~training.detection.model.losses.image_targets`). They are not
  turned into text labels: a wrong guess then costs nothing. Blocks that are
  mostly a COO sound effect (:mod:`training.detection.dataset.sfx`) stay background, since the
  detector is trained on dialogue only.
- **Hard pages:** pages where the checkpoint marks less than
  ``hard_recall`` of the dark ink inside the labelled boxes, so training
  can show them more often.

Hints are stored one JSON object per line (``{"id", "ignore", "ink_recall",
"hard"}``) in a file of their own; ``labels.jsonl`` is never changed.
Synthetic pages use the hints of the real page they were built on
(:func:`base_page_id`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..dataset.automask import BACKGROUND, IGNORE, TEXT
from ..dataset.export import PageRecord, page_id, read_gray
from ..dataset.manga109 import Box
from ..model.inference import Detections

logger = logging.getLogger(__name__)

DARK_INK = 170
"""Grey level at or below which a labelled text pixel counts as ink."""


@dataclass
class PageHint:
    """Hints for one page.

    Attributes:
        id: The page id.
        ignore: ``[x0, y0, x1, y1]`` regions with unlabelled text.
        ink_recall: Share of the dark labelled ink the checkpoint marked
            (``None`` when the page has too little labelled ink to judge).
        hard: Whether the page should be shown more often.
    """

    id: str
    ignore: list[list[int]] = field(default_factory=list)
    ink_recall: float | None = None
    hard: bool = False


def _cover(boxes: Iterable[Iterable[float]], shape: tuple[int, int], pad: int = 0) -> np.ndarray:
    covered = np.zeros(shape, dtype=bool)
    height, width = shape
    for x0, y0, x1, y1 in boxes:
        covered[max(0, int(y0) - pad):min(height, int(np.ceil(y1)) + pad),
                max(0, int(x0) - pad):min(width, int(np.ceil(x1)) + pad)] = True
    return covered


def _share(covered: np.ndarray, box: Iterable[float]) -> float:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    area = covered[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return float(area.mean()) if area.size else 1.0


def unboxed_regions(found: np.ndarray, label_boxes: Iterable[Iterable[float]],
                    shape: tuple[int, int], *, sfx_boxes: Iterable[Box] = (),
                    max_label_share: float = 0.3, max_sfx_share: float = 0.5,
                    min_area: int = 100, pad: int = 4) -> list[list[int]]:
    """Found boxes that sit where the page has no label: the ignore regions.

    Args:
        found: ``(M, 4)`` x0,y0,x1,y1 boxes from the checkpoint, page pixels.
        label_boxes: The page's labelled text boxes.
        shape: ``(height, width)`` of the page.
        sfx_boxes: Sound-effect boxes of the page (kept as background).
        max_label_share: Drop a found box if more than this share of it lies
            in (slightly grown) labelled boxes: that text is labelled already.
        max_sfx_share: Drop a found box if more than this share of it is a
            sound effect.
        min_area: Drop found boxes smaller than this (pixels).
        pad: Pixels added around each kept region (clipped to the page).

    Returns:
        Integer ``[x0, y0, x1, y1]`` regions.
    """
    height, width = shape
    labelled = _cover(label_boxes, shape, pad=4)
    sfx = _cover(((b.x0, b.y0, b.x1, b.y1) for b in sfx_boxes), shape)
    regions = []
    for box in np.asarray(found, dtype=np.float32).reshape(-1, 4):
        x0, y0, x1, y1 = box
        if (x1 - x0) * (y1 - y0) < min_area:
            continue
        if _share(labelled, box) > max_label_share or _share(sfx, box) > max_sfx_share:
            continue
        regions.append([max(0, int(x0) - pad), max(0, int(y0) - pad),
                        min(width, int(np.ceil(x1)) + pad), min(height, int(np.ceil(y1)) + pad)])
    return regions


def boxed_ink_recall(gray: np.ndarray, mask: np.ndarray, label_boxes: Iterable[Iterable[float]],
                     predicted: np.ndarray) -> tuple[float, int]:
    """``(recall, ink)``: share of the dark labelled ink inside label boxes that
    ``predicted`` (bool, page size) marks, and how many such ink pixels there are."""
    ink = (mask == TEXT) & (gray <= DARK_INK) & _cover(label_boxes, mask.shape)
    total = int(ink.sum())
    return (float((ink & predicted).sum()) / total if total else 1.0), total


def page_hint(record: PageRecord, gray: np.ndarray, mask: np.ndarray, detections: Detections, *,
              sfx_boxes: Iterable[Box] = (), hard_recall: float = 0.6, min_ink: int = 200,
              mask_threshold: float = 0.5) -> PageHint:
    """Hints for one page from the checkpoint's ``detections`` on it.

    A page is ``hard`` when it has at least ``min_ink`` dark labelled ink
    pixels and the checkpoint marks less than ``hard_recall`` of them.
    """
    regions = unboxed_regions(detections.boxes, record.boxes, mask.shape, sfx_boxes=sfx_boxes)
    recall, ink = boxed_ink_recall(gray, mask, record.boxes, detections.mask > mask_threshold)
    judged = ink >= min_ink
    return PageHint(record.id, regions, round(recall, 4) if judged else None,
                    judged and recall < hard_recall)


def make_hints(detect: Callable[[np.ndarray], Detections], base_dir: Path,
               records: list[PageRecord], *, sfx: dict[str, list[Box]] | None = None,
               hard_recall: float = 0.6, min_ink: int = 200) -> list[PageHint]:
    """Run ``detect`` on every page and return its :class:`PageHint`."""
    hints = []
    for n, record in enumerate(records, 1):
        gray = read_gray(base_dir / record.image)
        mask = read_gray(base_dir / record.mask)
        hints.append(page_hint(record, gray, mask, detect(gray),
                               sfx_boxes=(sfx or {}).get(record.id, ()),
                               hard_recall=hard_recall, min_ink=min_ink))
        if n % 500 == 0:
            logger.info("Hints for %d / %d pages", n, len(records))
    return hints


_WORKER: dict = {}


def _init_worker(checkpoint: Path, device: str, score_threshold: float, base_dir: Path,
                 sfx: dict[str, list[Box]], hard_recall: float, min_ink: int) -> None:
    import cv2
    import torch

    from ..model.inference import predict
    from .loop import load_model

    cv2.setNumThreads(1)  # one process per worker already
    torch.set_num_threads(1)
    model = load_model(checkpoint, device)
    _WORKER.update(base_dir=base_dir, sfx=sfx, hard_recall=hard_recall, min_ink=min_ink,
                   detect=lambda gray: predict(model, gray, score_threshold=score_threshold,
                                               device=device))


def _hint_one(record: PageRecord) -> PageHint:
    w = _WORKER
    gray = read_gray(w["base_dir"] / record.image)
    mask = read_gray(w["base_dir"] / record.mask)
    return page_hint(record, gray, mask, w["detect"](gray), sfx_boxes=w["sfx"].get(record.id, ()),
                     hard_recall=w["hard_recall"], min_ink=w["min_ink"])


def make_hints_parallel(checkpoint: Path, base_dir: Path, records: list[PageRecord], *,
                        workers: int, device: str = "cpu", score_threshold: float = 0.2,
                        sfx: dict[str, list[Box]] | None = None, hard_recall: float = 0.6,
                        min_ink: int = 200) -> list[PageHint]:
    """:func:`make_hints` with ``workers`` processes, each with its own model copy.

    The per-page work (decoding boxes, comparing masks) runs on the CPU, so
    one process can't keep a GPU busy. Results come back in ``records``
    order and equal a single-process run.
    """
    import multiprocessing
    import os

    args = (checkpoint, device, score_threshold, base_dir, sfx or {}, hard_recall, min_ink)
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ.setdefault(name, "1")
    hints = []
    try:
        with multiprocessing.get_context("spawn").Pool(workers, _init_worker, args) as pool:
            for n, hint in enumerate(pool.imap(_hint_one, records, chunksize=4), 1):
                hints.append(hint)
                if n % 500 == 0:
                    logger.info("Hints for %d / %d pages", n, len(records))
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return hints


def write_hints(path: Path, hints: Iterable[PageHint]) -> None:
    """Write ``hints`` as JSON lines (atomically)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(asdict(h)) + "\n" for h in hints), encoding="utf-8")
    tmp.replace(path)


def read_hints(path: Path) -> dict[str, PageHint]:
    """Hints by page id from a file written by :func:`write_hints`."""
    hints = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            hint = PageHint(**json.loads(line))
            hints[hint.id] = hint
    return hints


def base_page_id(record: PageRecord) -> str:
    """The real page a record shows: itself, or for a synthetic page the
    exported page it was built on."""
    if record.source == "synthetic":
        return page_id(record.book, record.index, record.side)
    return record.id


def paint_ignore(mask: np.ndarray, regions: Iterable[Iterable[int]]) -> np.ndarray:
    """Copy of ``mask`` with the ``BACKGROUND`` pixels of ``regions`` set to ``IGNORE``.

    Labelled ``TEXT`` (and existing ``IGNORE``) pixels are left as they are.
    """
    out = mask.copy()
    inside = _cover(regions, mask.shape)
    out[inside & (out == BACKGROUND)] = IGNORE
    return out


def summarize(hints: Iterable[PageHint]) -> dict[str, int | float]:
    """Counts for logs: pages, pages with regions, regions, hard pages."""
    hints = list(hints)
    return {"pages": len(hints),
            "pages_with_ignore": sum(1 for h in hints if h.ignore),
            "ignore_regions": sum(len(h.ignore) for h in hints),
            "hard_pages": sum(1 for h in hints if h.hard)}
