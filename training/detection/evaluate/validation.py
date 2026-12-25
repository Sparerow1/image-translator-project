"""Validation that picks a training round by how clean the erased page is (D10).

``score_v2`` on 300 ordinary pages picked det-v4's round 2, which is no better
than det-v3 on hard text. A round is now judged on two sets of pages from the
validation books, neither of them trained on:

- **real:** the exported pages (``val``);
- **hard:** synthetic pages with large lettering, notes, side text and printed
  paragraphs drawn on those books (``val-hard``). Their labels are exact.

``erase_score`` is ``100 - text left``: the share of letter pixels the app's
erase step leaves behind (:mod:`training.detection.evaluate.erase_check`), as
the geometric mean of both sets, so halving it counts the same on either. A
round that erases more than ``max_stray`` art pixels per real page ranks below
every round that doesn't.

With ``hints`` (made on the validation books), text Manga109 never labelled
counts neither as a wrong box nor as erased art. The hints hold what an
earlier checkpoint found, so that checkpoint's false alarms are excused too.

The hand-checked hard-case set stays out of this: it is the final test.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np

from ..dataset.export import PageRecord, read_gray
from ..model.inference import Detections
from ..train.hints import PageHint
from .erase_check import apply_hint, page_counts, summarize
from .pool import score_in_pool
from .scores import VAL_HARD, Scores, split_records

logger = logging.getLogger(__name__)

MAX_STRAY = 3550.0
"""Most erased art pixels per real page a round may have (CTD's level, D10)."""

MAX_STRAY_WITH_HINTS = 1600.0
"""The same when hints excuse unlabelled text (CTD: 1,573 on 300 val pages, 2026-12-25)."""

FLOOR_PCT = 0.01
"""Text left below this counts as this, so a perfect set can't hide the other one."""

OVER_LIMIT = 100.0
"""Taken off the score of a round over ``max_stray``: below every round within it."""

ERASE_KEYS = ("ink_left_pct", "text_left_pct", "text_left_outside_box_pct",
              "text_left_inside_box_pct", "stray_px_per_page")

_WORKER: dict = {}


def erase_score(real: dict, hard: dict | None, max_stray: float = MAX_STRAY) -> float:
    """The score of one round (higher is better); see the module docstring.

    Args:
        real: :func:`~training.detection.evaluate.erase_check.summarize` of the real pages.
        hard: The same for the hard pages, or ``None`` to judge the real pages alone.
        max_stray: Limit on the real pages' ``stray_px_per_page``.
    """
    left = [max(FLOOR_PCT, part["text_left_pct"]) for part in (real, hard) if part is not None]
    score = 100.0 - math.prod(left) ** (1 / len(left))
    stray = real["stray_px_per_page"]
    return score if stray <= max_stray else score - OVER_LIMIT - stray / max(max_stray, 1.0)


def _init_worker(hints: dict[str, PageHint]) -> None:
    cv2.setNumThreads(1)
    _WORKER["hints"] = hints


def _score(item: tuple[Path, PageRecord, Detections]) -> tuple[dict[str, int], Scores]:
    base, record, found = item
    gray, truth = read_gray(base / record.image), read_gray(base / record.mask)
    labels = np.asarray(record.boxes, np.float32).reshape(-1, 4)
    truth, excused = apply_hint(_WORKER["hints"], record, truth, labels, found.boxes)
    counts = page_counts(gray, truth, labels, found.boxes, found.mask)
    counts["pred"] -= int(excused.sum())
    scores = Scores()
    scores.add(record.id, Detections(found.boxes[~excused], found.scores[~excused], found.mask),
               labels, truth)
    return counts, scores


def merge(parts: list[Scores]) -> Scores:
    """The totals of several :class:`Scores` (page lists joined)."""
    total = Scores()
    for part in parts:
        for field in fields(Scores):
            setattr(total, field.name, getattr(total, field.name) + getattr(part, field.name))
    return total


def validate_detector(detect: Callable[[np.ndarray], Detections], data_dir: Path, *,
                      pages: int | None = None, hints: dict[str, PageHint] | None = None,
                      hard: bool = True, max_stray: float | None = None, workers: int = 1
                      ) -> dict:
    """Score a detector on the validation books.

    Args:
        detect: Page (uint8 grey) to detections, run in this process.
        data_dir: The dataset folder.
        pages: Real pages to score, spread evenly over the books; ``None`` = all.
            The hard pages are always all scored.
        hints: Page hints of the validation books (unlabelled text).
        hard: Use the hard pages if there are any (a warning if not).
        max_stray: See :func:`erase_score`; ``None`` = CTD's level, which is
            :data:`MAX_STRAY_WITH_HINTS` with hints and :data:`MAX_STRAY` without.
        workers: Scoring processes; the result does not depend on it.

    Returns:
        The box and mask scores of the real pages (as before), their erase
        numbers, the hard pages' as ``hard_*``, and ``erase_score``.
    """
    if max_stray is None:
        max_stray = MAX_STRAY_WITH_HINTS if hints else MAX_STRAY
    base, records = split_records(data_dir, "val", pages)
    work = [(base, record) for record in records]
    if hard:
        if (data_dir / "synthetic" / "val" / "labels.jsonl").is_file():
            hard_base, hard_records = split_records(data_dir, VAL_HARD)
            work += [(hard_base, record) for record in hard_records]
        else:
            logger.warning("No hard validation pages in %s: rounds are judged on ordinary "
                           "pages only", data_dir / "synthetic" / "val")

    def predictions() -> Iterator[tuple[Path, PageRecord, Detections]]:
        for folder, record in work:
            found = detect(read_gray(folder / record.image))
            yield folder, record, Detections(found.boxes, found.scores,
                                             (found.mask > 0.5).astype(np.uint8))

    results = list(score_in_pool(_score, predictions(), workers=workers,
                                 initializer=_init_worker, initargs=(hints or {},)))
    out: dict = {}
    summaries: list[dict | None] = []
    for prefix, part in (("", results[:len(records)]), ("hard_", results[len(records):])):
        if prefix and not part:
            summaries.append(None)
            continue
        erase = summarize(counts for counts, _ in part)
        summaries.append(erase)
        scores = merge([page for _, page in part]).summary()
        out.update({prefix + key: value for key, value in scores.items()})
        out.update({prefix + key: erase[key] for key in ERASE_KEYS})
    stray = summaries[0]["stray_px_per_page"]
    if stray > max_stray:
        logger.warning("Erases %.0f art pixels per page, over the limit of %.0f: ranked below "
                       "every round within it", stray, max_stray)
    out["erase_score"] = erase_score(summaries[0], summaries[1], max_stray)
    return out
