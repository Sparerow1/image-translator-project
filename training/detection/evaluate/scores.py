"""Score the text detector: box precision/recall/F1 and mask quality (D10).

- **Boxes:** a predicted box is a hit if it overlaps a not-yet-matched true
  box with IoU >= ``iou`` (predictions are matched highest score first).
- **Mask:** pixel precision/recall/F1/IoU of ``mask > 0.5`` against the
  true mask, skipping ``IGNORE`` pixels. Totals are summed over all pages,
  so big pages count more than small ones. ``mask_f1_1px`` forgives a
  1-pixel shift at letter edges: a predicted pixel counts as right if a
  true text pixel is at most one step (up/down/left/right) away, and a
  true pixel as found if a predicted pixel is.
- **Blocks:** ``block_recall`` is the share of labelled boxes (with at
  least :data:`MIN_BLOCK_INK` text pixels) whose text pixels are at least
  half marked: it counts text the model skips entirely.
- ``score`` is the mean of box F1 and mask F1 (used to pick ``det-v1``);
  ``score_v2`` is the mean of box F1, ``mask_f1_1px`` and ``block_recall``.

The same code scores the validation books during training, the
hand-checked test set (approved pages only) and, later, CTD.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..dataset.automask import IGNORE, TEXT
from ..dataset.export import PageRecord, read_gray, read_labels
from ..model.inference import Detections

logger = logging.getLogger(__name__)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU ``(len(a), len(b))`` of x0,y0,x1,y1 boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x1 - x0).clip(0) * (y1 - y0).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_boxes(pred: np.ndarray, truth: np.ndarray, iou: float = 0.5) -> int:
    """Number of hits; ``pred`` must be sorted by score, highest first."""
    overlaps = box_iou(pred, truth)
    used = np.zeros(len(truth), dtype=bool)
    hits = 0
    for row in overlaps:
        candidates = np.where(~used & (row >= iou))[0]
        if len(candidates):
            used[candidates[np.argmax(row[candidates])]] = True
            hits += 1
    return hits


MIN_BLOCK_INK = 30
"""Fewest labelled text pixels for a box to count in ``block_recall``."""

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _grow(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _CROSS).astype(bool)


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


@dataclass
class Scores:
    """Running totals; read the derived numbers with :meth:`summary`."""

    pages: int = 0
    box_hits: int = 0
    box_pred: int = 0
    box_true: int = 0
    pixel_tp: int = 0
    pixel_fp: int = 0
    pixel_fn: int = 0
    near_pred: int = 0
    """Predicted pixels within 1 px of true text (1-px-tolerant precision)."""
    pred_pixels: int = 0
    near_true: int = 0
    """True text pixels within 1 px of a predicted pixel (1-px-tolerant recall)."""
    true_pixels: int = 0
    blocks: int = 0
    blocks_found: int = 0
    per_page: list[dict] = field(default_factory=list)

    def add(self, page_id: str, detections: Detections, truth_boxes: np.ndarray,
            truth_mask: np.ndarray, iou: float = 0.5) -> None:
        """Add one page."""
        hits = match_boxes(detections.boxes, truth_boxes, iou)
        valid = truth_mask != IGNORE
        pred = (detections.mask > 0.5) & valid
        true = (truth_mask == TEXT) & valid
        tp = int((pred & true).sum())
        fp = int((pred & ~true).sum())
        fn = int((~pred & true).sum())
        self.near_pred += int((pred & _grow(true)).sum())
        self.pred_pixels += int(pred.sum())
        self.near_true += int((true & _grow(pred)).sum())
        self.true_pixels += int(true.sum())
        for x0, y0, x1, y1 in np.asarray(truth_boxes, dtype=np.float32).reshape(-1, 4):
            area = (slice(max(0, int(y0)), max(0, int(np.ceil(y1)))),
                    slice(max(0, int(x0)), max(0, int(np.ceil(x1)))))
            ink = int(true[area].sum())
            if ink >= MIN_BLOCK_INK:
                self.blocks += 1
                self.blocks_found += int((true[area] & pred[area]).sum() >= 0.5 * ink)
        self.pages += 1
        self.box_hits += hits
        self.box_pred += len(detections.boxes)
        self.box_true += len(truth_boxes)
        self.pixel_tp += tp
        self.pixel_fp += fp
        self.pixel_fn += fn
        self.per_page.append({"id": page_id, "hits": hits, "pred": len(detections.boxes),
                              "true": len(truth_boxes), "tp": tp, "fp": fp, "fn": fn})

    def summary(self) -> dict[str, float]:
        """Precision/recall/F1 for boxes and mask, mask IoU, and the combined score."""
        bp = _ratio(self.box_hits, self.box_pred)
        br = _ratio(self.box_hits, self.box_true)
        mp = _ratio(self.pixel_tp, self.pixel_tp + self.pixel_fp)
        mr = _ratio(self.pixel_tp, self.pixel_tp + self.pixel_fn)
        box_f1 = _ratio(2 * bp * br, bp + br)
        mask_f1 = _ratio(2 * mp * mr, mp + mr)
        tp1 = _ratio(self.near_pred, self.pred_pixels)
        tr1 = _ratio(self.near_true, self.true_pixels)
        mask_f1_1px = _ratio(2 * tp1 * tr1, tp1 + tr1)
        block_recall = _ratio(self.blocks_found, self.blocks)
        return {
            "pages": self.pages,
            "box_precision": bp, "box_recall": br, "box_f1": box_f1,
            "mask_precision": mp, "mask_recall": mr, "mask_f1": mask_f1,
            "mask_iou": _ratio(self.pixel_tp, self.pixel_tp + self.pixel_fp + self.pixel_fn),
            "mask_f1_1px": mask_f1_1px, "block_recall": block_recall,
            "score": (box_f1 + mask_f1) / 2,
            "score_v2": (box_f1 + mask_f1_1px + block_recall) / 3,
        }


def load_pages(base_dir: Path, records: Iterable[PageRecord]
               ) -> Iterable[tuple[PageRecord, np.ndarray, np.ndarray]]:
    """Yield ``(record, gray, mask)`` for records stored under ``base_dir``."""
    for record in records:
        yield record, read_gray(base_dir / record.image), read_gray(base_dir / record.mask)


def evaluate_pages(detect: Callable[[np.ndarray], Detections], base_dir: Path,
                   records: list[PageRecord], *, iou: float = 0.5) -> Scores:
    """Run ``detect`` on every page and score it.

    Args:
        detect: Page (uint8 grey) to :class:`~training.detection.model.inference.Detections`.
        base_dir: Folder the records' ``image``/``mask`` paths are relative to.
        records: Pages to score.
        iou: Box match threshold.
    """
    scores = Scores()
    for record, gray, mask in load_pages(base_dir, records):
        truth = np.asarray(record.boxes, dtype=np.float32).reshape(-1, 4)
        scores.add(record.id, detect(gray), truth, mask, iou)
    return scores


HAND_CHECKED = ("testset", "hardset")
"""Splits read from a review folder of the same name (approved pages only)."""

VAL_HARD = "val-hard"
"""The synthetic hard pages drawn on the validation books (``synthetic/val``)."""


def split_records(data_dir: Path, split: str, limit: int | None = None
                  ) -> tuple[Path, list[PageRecord]]:
    """Base folder and records for a Manga109 split, or the approved test set.

    ``split`` is ``train``/``val``/``test`` (the exported Manga109 pages),
    ``testset`` (the hand-checked pages the user approved), ``hardset``
    (the approved pages of the hard-case set) or :data:`VAL_HARD`. Pages without text are kept:
    false alarms on them count too.
    """
    if split in HAND_CHECKED:
        from ..testset.core import ReviewStatus, TestSet

        test_set = TestSet.load(data_dir / split)
        records = [r for r in test_set.records
                   if test_set.reviews[r.id].status is ReviewStatus.APPROVED]
        base = test_set.root
    else:
        base = (data_dir / "synthetic" / "val" if split == VAL_HARD
                else data_dir / "manga109" / split)
        records = read_labels(base / "labels.jsonl")
    if limit is not None and limit < len(records):
        # Spread over every book, deterministic. (A whole-number step stopped
        # early: 300 of the 2,384 val pages left out the last book.)
        records = [records[i * len(records) // limit] for i in range(limit)]
    return base, records


def scores_as_dict(scores: Scores) -> dict:
    """Summary plus raw totals (no per-page list), for JSON logs."""
    raw = asdict(scores)
    raw.pop("per_page")
    return {**scores.summary(), **raw}
