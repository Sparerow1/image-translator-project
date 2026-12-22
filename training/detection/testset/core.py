"""Hand-checked test set: ~200 real test-split pages with corrected masks (D10).

Auto masks are unsure exactly on the hard boxes, so they can't be used to
judge a model there. The test set fixes that:

1. :func:`build_test_set` picks pages from the *test* books only (never
   trained on), spread evenly over the books, and writes a draft mask for
   every box, including boxes whose auto mask failed the quality check
   (those are *flagged* for checking).
2. A first checking pass (:func:`apply_box_fix`) redoes flagged boxes with
   another method (inverted polarity, local threshold) or leaves them for
   the brush.
3. The user corrects and approves every page in the review tool
   (:mod:`training.detection.testset.review_tool`). Only ``approved`` pages count in evaluation.

The **hard-case set** (:func:`build_hard_set`, default ``<export>/hardset``)
uses the same layout and review tool for pages picked for what the
detector finds hard: titles, outlined or two-tone letters, side text,
handwriting. Manga109 boxes only cover ordinary dialogue there, so the
user draws boxes for the rest and fills them (:func:`add_box`,
:func:`fill_box`). Its pages can also come from outside Manga109 (the
user's local sample pages), with no boxes at all. Labels: whole letters
including their outline; arrows and hearts that belong to a note are
text; sound effects are not.

Layout under ``out`` (default ``<export>/testset``)::

    images/<id>.jpg   masks/<id>.png   drafts/<id>.png   review.json

``masks`` are edited; ``drafts`` keep the original drafts for comparison.
Test masks have only ``TEXT``/``BACKGROUND`` (plus ``IGNORE`` for gutter
slivers of boxes cut by the spread split).
"""

from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from ..dataset.automask import (
    BACKGROUND,
    IGNORE,
    TEXT,
    AutoMaskConfig,
    MaskStatus,
    box_mask,
    page_mask,
    polarity_letters,
)
from ..dataset.export import PageRecord, read_gray, read_labels, write_image
from ..dataset.manga109 import Box

DEFAULT_COUNT = 200
MANUAL_STATUS = "manual"
"""``box_status`` of a box the user drew in the review tool."""
MIN_BOX_PX = 4
"""Smallest width/height of a drawn box."""


class ReviewStatus(str, Enum):
    """How far a test page has been checked."""

    DRAFT = "draft"
    CHECKED = "checked"
    """Flagged boxes had a first checking pass; still needs the user's final check."""
    APPROVED = "approved"
    """The user checked (and if needed corrected) the whole page."""


class BoxFix(str, Enum):
    """Ways to redo one box's draft mask."""

    ACCEPT = "accept"
    """The draft is right."""
    INVERT = "invert"
    """Light letters on a dark background."""
    LOCAL = "local"
    """Local (adaptive) threshold, for uneven or grey backgrounds."""
    TONE = "tone"
    """Remove screentone dots from the current mask (see :func:`remove_tone`)."""
    MANUAL = "manual"
    """Needs the brush in the review tool."""


@dataclass(slots=True)
class PageReview:
    """Review state of one test page."""

    status: ReviewStatus = ReviewStatus.DRAFT
    flagged: list[int] = field(default_factory=list)
    """Indexes of boxes still to check (draft failed its quality check, or MANUAL)."""
    notes: str = ""


@dataclass(slots=True)
class TestSet:
    """The test pages, their labels and review state."""

    __test__ = False  # not a pytest test class, despite the name

    root: Path
    records: list[PageRecord]
    reviews: dict[str, PageReview]

    def record(self, page_id: str) -> PageRecord:
        for record in self.records:
            if record.id == page_id:
                return record
        raise KeyError(page_id)

    def mask_path(self, page_id: str) -> Path:
        return self.root / "masks" / f"{page_id}.png"

    def image_path(self, page_id: str) -> Path:
        return self.root / "images" / f"{page_id}.jpg"

    def save(self) -> None:
        """Write ``review.json`` (labels and review state)."""
        data = {
            "pages": [asdict(record) for record in self.records],
            "reviews": {pid: {"status": review.status.value, "flagged": review.flagged,
                              "notes": review.notes}
                        for pid, review in self.reviews.items()},
        }
        tmp = self.root / "review.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.root / "review.json")

    @classmethod
    def load(cls, root: Path) -> TestSet:
        data = json.loads((root / "review.json").read_text(encoding="utf-8"))
        records = [PageRecord(**page) for page in data["pages"]]
        reviews = {pid: PageReview(ReviewStatus(r["status"]), list(r["flagged"]), r["notes"])
                   for pid, r in data["reviews"].items()}
        return cls(root, records, reviews)

    def counts(self) -> dict[str, int]:
        """Number of pages per review status."""
        counts = dict.fromkeys((s.value for s in ReviewStatus), 0)
        for review in self.reviews.values():
            counts[review.status.value] += 1
        return counts

    def reopen(self, page_id: str, flagged: list[int], note: str = "") -> None:
        """Send a page back for checking: ``CHECKED``, with ``flagged`` boxes framed.

        An approved page stops counting in evaluation until it is approved
        again. Call :meth:`save` afterwards.

        Raises:
            KeyError: if ``page_id`` is not in the test set.
            IndexError: if a flagged box index does not exist on the page.
        """
        review = self.reviews[page_id]
        boxes = len(self.record(page_id).boxes)
        if any(not 0 <= index < boxes for index in flagged):
            raise IndexError(f"{page_id} has {boxes} boxes; flagged {flagged}")
        review.status = ReviewStatus.CHECKED
        review.flagged = sorted(set(flagged))
        review.notes = note


def select_pages(records: list[PageRecord], count: int = DEFAULT_COUNT,
                 seed: int = 0) -> list[PageRecord]:
    """Pick ``count`` pages that have text, spread evenly over books.

    Books take turns (round-robin) so a long book can't dominate; within a
    book the pages are shuffled with ``seed``.
    """
    rng = random.Random(seed)
    by_book: dict[str, list[PageRecord]] = defaultdict(list)
    for record in records:
        if record.boxes:
            by_book[record.book].append(record)
    for pages in by_book.values():
        rng.shuffle(pages)
    queues = [by_book[book] for book in sorted(by_book)]
    chosen: list[PageRecord] = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop())
    return sorted(chosen, key=lambda record: record.id)


def build_test_set(export_dir: Path, out: Path | None = None, *,
                   count: int = DEFAULT_COUNT, seed: int = 0,
                   config: AutoMaskConfig | None = None) -> TestSet:
    """Create the test set from the exported ``test`` split.

    Raises:
        FileExistsError: if ``out`` already has a ``review.json`` (so checked
            work is never overwritten).
    """
    split_dir = export_dir / "manga109" / "test"
    out = out or export_dir / "testset"
    if (out / "review.json").exists():
        raise FileExistsError(f"Test set already exists: {out}")
    records = select_pages(read_labels(split_dir / "labels.jsonl"), count, seed)
    reviews = {record.id: PageReview(flagged=_draft_manga109_page(split_dir, record, out, config))
               for record in records}
    test_set = TestSet(out, records, reviews)
    test_set.save()
    return test_set


def _draft_manga109_page(split_dir: Path, record: PageRecord, out: Path,
                         config: AutoMaskConfig | None) -> list[int]:
    """Copy one exported page into ``out`` with its draft mask; return flagged boxes.

    ``record`` is updated in place (``box_status``, paths relative to ``out``).
    """
    gray = read_gray(split_dir / record.image)
    boxes = [Box(*box) for box in record.boxes]
    # Gutter slivers (ignore regions in the export) stay ignore, except
    # where a kept box's letters stick out into them (TEXT wins).
    exported = read_gray(split_dir / record.mask)
    mask, results = page_mask(gray, boxes, config=config, keep_failed=True)
    sliver = (exported == IGNORE) & ~_inside_any(boxes, mask.shape) & (mask != TEXT)
    mask[sliver] = IGNORE
    record.box_status = [result.status.value for result in results]
    (out / "images").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(split_dir / record.image, out / "images" / f"{record.id}.jpg")
    write_image(out / "masks" / f"{record.id}.png", mask)
    write_image(out / "drafts" / f"{record.id}.png", mask)
    record.image, record.mask = f"images/{record.id}.jpg", f"masks/{record.id}.png"
    return [i for i, r in enumerate(results) if r.status is MaskStatus.FAIL]


def build_hard_set(export_dir: Path, page_ids: Sequence[str], images: Sequence[Path] = (),
                   out: Path | None = None, *, config: AutoMaskConfig | None = None,
                   image_prefix: str = "samples") -> TestSet:
    """Create the hard-case set from chosen test-split pages and outside images.

    Manga109 pages get the same drafts as the test set (letters of their
    dialogue boxes, failed boxes flagged). Each outside image is stored
    grey as ``<image_prefix>__<file stem>`` with no boxes and an empty mask:
    the user draws its boxes in the review tool. Pages keep the order given.

    Args:
        export_dir: The export folder (its ``manga109/test`` split is read).
        page_ids: Test-split page ids, e.g. ``PrismHeart__088_L``.
        images: Outside page images (any format OpenCV reads).
        out: Output folder (default ``<export_dir>/hardset``).
        image_prefix: Id prefix and ``book`` of the outside pages.

    Raises:
        FileExistsError: if ``out`` already has a ``review.json``.
        KeyError: if a page id is not in the test split.
        ValueError: if a page id or image appears twice, or an image can't be read.
    """
    split_dir = export_dir / "manga109" / "test"
    out = out or export_dir / "hardset"
    if (out / "review.json").exists():
        raise FileExistsError(f"Hard-case set already exists: {out}")
    by_id = {record.id: record for record in read_labels(split_dir / "labels.jsonl")}
    ids = list(page_ids) + [f"{image_prefix}__{Path(path).stem}" for path in images]
    if len(set(ids)) != len(ids):
        raise ValueError("A page id or image appears twice")
    missing = [pid for pid in page_ids if pid not in by_id]
    if missing:
        raise KeyError(f"Not in the test split: {missing}")
    outside = []                       # read first, so a bad image writes nothing
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Can't read image: {path}")
        outside.append((f"{image_prefix}__{Path(path).stem}", gray))
    records: list[PageRecord] = []
    reviews: dict[str, PageReview] = {}
    for pid in page_ids:
        record = by_id[pid]
        reviews[pid] = PageReview(flagged=_draft_manga109_page(split_dir, record, out, config))
        records.append(record)
    for pid, gray in outside:
        write_image(out / "images" / f"{pid}.jpg", gray)
        empty = np.full(gray.shape, BACKGROUND, np.uint8)
        write_image(out / "masks" / f"{pid}.png", empty)
        write_image(out / "drafts" / f"{pid}.png", empty)
        records.append(PageRecord(id=pid, image=f"images/{pid}.jpg", mask=f"masks/{pid}.png",
                                  source=image_prefix, width=gray.shape[1],
                                  height=gray.shape[0], book=image_prefix))
        reviews[pid] = PageReview()
    hard_set = TestSet(out, records, reviews)
    hard_set.save()
    return hard_set


class FillMethod(str, Enum):
    """How :func:`fill_box` finds the letters in a box."""

    DARK = "dark"
    """Dark letter shapes (on a lighter background)."""
    LIGHT = "light"
    """Light letter shapes (on a darker background)."""
    OUTLINED = "outlined"
    """Dark and light shapes together: letters with a contrasting outline, whole."""
    LOCAL = "local"
    """Darker than their surroundings (local threshold), for grey or uneven backgrounds."""


def fill_box(gray: np.ndarray, mask: np.ndarray, box: Box, method: FillMethod,
             config: AutoMaskConfig | None = None) -> np.ndarray:
    """Add the letters ``method`` finds in ``box`` to the mask as ``TEXT``.

    Unlike the auto masks, no polarity is chosen for the user: ``DARK`` and
    ``LIGHT`` take one polarity each, ``OUTLINED`` both. Only adds; existing
    paint stays. Letters may reach a few pixels past the
    box (``config.pad_px``), as in the auto masks.

    Returns:
        A new mask; ``mask`` is not modified.
    """
    if method is FillMethod.LOCAL:
        found = local_threshold_mask(gray, box, config) == TEXT
    else:
        found = np.zeros(gray.shape, dtype=bool)
        polarities = {FillMethod.DARK: (False,), FillMethod.LIGHT: (True,),
                      FillMethod.OUTLINED: (False, True)}[method]
        for inverted in polarities:
            r, kept = polarity_letters(gray, box, inverted, config)
            found[r.y0:r.y1, r.x0:r.x1] |= kept
    out = mask.copy()
    out[found] = TEXT
    return out


def clear_box(mask: np.ndarray, box: Box, other_boxes: Sequence[Box] = (),
              config: AutoMaskConfig | None = None) -> np.ndarray:
    """Return a copy of ``mask`` with the ``TEXT`` around ``box`` set to ``BACKGROUND``.

    Clears the box grown by ``config.pad_px`` (the area :func:`fill_box` can
    paint, so a fill can always be cleared), except pixels inside
    ``other_boxes``, whose letters are kept. ``IGNORE`` stays.
    """
    pad = (config or AutoMaskConfig()).pad_px
    height, width = mask.shape
    area = np.zeros(mask.shape, dtype=bool)
    area[max(0, box.y0 - pad):min(height, box.y1 + pad),
         max(0, box.x0 - pad):min(width, box.x1 + pad)] = True
    area &= ~_inside_any(list(other_boxes), mask.shape)
    area[box.y0:box.y1, box.x0:box.x1] = True          # the box itself always clears
    out = mask.copy()
    out[area & (out == TEXT)] = BACKGROUND
    return out


def add_box(test_set: TestSet, page_id: str, box: Box) -> int:
    """Add a user-drawn box to a page (``box_status`` ``manual``); return its index.

    Corners are rounded to whole pixels and the box is clipped to the page.
    Call :meth:`TestSet.save` afterwards.

    Raises:
        ValueError: if the clipped box is narrower or shorter than ``MIN_BOX_PX``.
    """
    record = test_set.record(page_id)
    xs = sorted((int(round(box.x0)), int(round(box.x1))))
    ys = sorted((int(round(box.y0)), int(round(box.y1))))
    x0, y0 = max(0, xs[0]), max(0, ys[0])
    x1, y1 = min(record.width, xs[1]), min(record.height, ys[1])
    if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
        raise ValueError(f"Box too small: {(x0, y0, x1, y1)}")
    _align_box_lists(record)
    record.boxes.append([x0, y0, x1, y1])
    record.texts.append("")
    record.box_status.append(MANUAL_STATUS)
    return len(record.boxes) - 1


def remove_box(test_set: TestSet, page_id: str, index: int) -> None:
    """Remove box ``index`` from a page (its paint stays); renumber flags.

    Call :meth:`TestSet.save` afterwards.

    Raises:
        IndexError: if the page has no box ``index``.
    """
    record = test_set.record(page_id)
    if not 0 <= index < len(record.boxes):
        raise IndexError(f"{page_id} has {len(record.boxes)} boxes; asked for {index}")
    _align_box_lists(record)
    for items in (record.boxes, record.texts, record.box_status):
        del items[index]
    review = test_set.reviews[page_id]
    review.flagged = [i - (i > index) for i in review.flagged if i != index]


def box_at(boxes: list[list[int]], x: float, y: float) -> int | None:
    """Index of the smallest box containing ``(x, y)``, or ``None``."""
    hits = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    inside = [i for i, b in enumerate(boxes) if b[0] <= x < b[2] and b[1] <= y < b[3]]
    return min(inside, key=lambda i: hits[i]) if inside else None


def _align_box_lists(record: PageRecord) -> None:
    """Pad ``texts``/``box_status`` to ``len(boxes)`` (old records may be short)."""
    count = len(record.boxes)
    record.texts[:] = (record.texts + [""] * count)[:count]
    record.box_status[:] = (record.box_status + [MANUAL_STATUS] * count)[:count]


def _inside_any(boxes: list[Box], shape: tuple[int, int]) -> np.ndarray:
    inside = np.zeros(shape, dtype=bool)
    for box in boxes:
        inside[box.y0:box.y1, box.x0:box.x1] = True
    return inside


def local_threshold_mask(gray: np.ndarray, box: Box,
                         config: AutoMaskConfig | None = None) -> np.ndarray:
    """Letters in ``box`` by local threshold: darker than their surroundings.

    Shapes reaching outside the box are removed as in :mod:`training.detection.dataset.automask`.
    Returns a full-page ``uint8`` mask (``TEXT``/``BACKGROUND``) for the box.
    """
    config = config or AutoMaskConfig()
    crop = gray[box.y0:box.y1, box.x0:box.x1]
    block = max(15, (min(box.width, box.height) // 4) | 1)
    local = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY_INV, block, 15)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(local, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        touches = x == 0 or y == 0 or x + w == box.width or y + h == box.height
        big = max(w, h) > 0.9 * max(box.width, box.height)
        keep[label] = not (touches and big) and area >= 3
    out = np.zeros(gray.shape, dtype=np.uint8)
    out[box.y0:box.y1, box.x0:box.x1] = np.where(keep[labels], TEXT, BACKGROUND)
    return out


TONE_OPEN_PX = 3
"""White gaps narrower than this (the paper between tone dots) don't count as paper."""
TONE_RING_PX = 2
"""Width of the ring around a shape that must be paper."""
TONE_MIN_PAPER = 0.6
"""Share of that ring that must be solid paper for a tiny shape to stay."""


def remove_tone(gray: np.ndarray, mask: np.ndarray, box: Box,
                other_boxes: list[Box] | None = None,
                config: AutoMaskConfig | None = None) -> np.ndarray:
    """Remove screentone dots that a draft marked as letters.

    Letters printed on screentone almost always have a solid white halo, while
    tone dots are separated only by thin white gaps. So the paper is first
    "opened" (gaps narrower than ``TONE_OPEN_PX`` are closed) and each tiny
    shape (under ``config.tiny_px``, the size of a tone dot) of the mask near
    ``box`` is kept only if the ring around it is mostly that solid paper, as
    for an ellipsis dot or a furigana stroke inside the halo. Bigger shapes
    always stay: a thickness rule for filled areas of the drawing was tried
    and removed bold letters, so those, and dots that touch a letter or clump
    together, are left for the user, who still checks the box.

    Only pixels in ``box`` plus ``config.pad_px`` are changed, never pixels
    inside ``other_boxes``; the mask is only ever cleared, never added to.

    Args:
        gray: The page, ``uint8`` grey.
        mask: The page mask (``TEXT``/``BACKGROUND``/``IGNORE``); not modified.
        box: The box to clean.
        other_boxes: The page's other boxes, whose letters are protected.
        config: For ``pad_px`` and ``tiny_px``.

    Returns:
        A cleaned copy of ``mask``.
    """
    config = config or AutoMaskConfig()
    height, width = gray.shape
    x0, y0 = max(0, box.x0 - config.pad_px), max(0, box.y0 - config.pad_px)
    x1, y1 = min(width, box.x1 + config.pad_px), min(height, box.y1 + config.pad_px)
    out = mask.copy()
    crop = gray[y0:y1, x0:x1]
    letters = (mask[y0:y1, x0:x1] == TEXT).astype(np.uint8)
    if not letters.any():
        return out
    threshold, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = cv2.morphologyEx((crop > threshold).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((TONE_OPEN_PX, TONE_OPEN_PX), np.uint8)).astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(letters, connectivity=8)
    kernel = np.ones((3, 3), np.uint8)
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        m = TONE_RING_PX + 1
        window = (slice(max(0, y - m), y + h + m), slice(max(0, x - m), x + w + m))
        shape = labels[window] == label
        ring = cv2.dilate(shape.astype(np.uint8), kernel, iterations=TONE_RING_PX).astype(bool)
        ring &= ~shape
        # Tone dots are tiny; a bigger shape is a letter even if its halo is
        # thin or grey (or there is none).
        keep[label] = (area >= config.tiny_px or not ring.any()
                       or paper[window][ring].mean() >= TONE_MIN_PAPER)
    drop = (letters == 1) & ~keep[labels]
    if other_boxes:
        drop &= ~_inside_any(other_boxes, gray.shape)[y0:y1, x0:x1]
    out[y0:y1, x0:x1][drop] = BACKGROUND
    return out


def apply_box_fix(test_set: TestSet, page_id: str, box_index: int, fix: BoxFix,
                  config: AutoMaskConfig | None = None) -> None:
    """Redo one box's mask in the editable mask and update its flag.

    ``ACCEPT``/``INVERT``/``LOCAL``/``TONE`` clear the flag; ``MANUAL`` keeps it so the
    review tool shows it. A page with no flags left becomes ``CHECKED``
    (unless already ``APPROVED``).
    """
    record = test_set.record(page_id)
    review = test_set.reviews[page_id]
    box = Box(*record.boxes[box_index])
    if fix in (BoxFix.INVERT, BoxFix.LOCAL):
        gray = read_gray(test_set.image_path(page_id))
        mask = read_gray(test_set.mask_path(page_id))
        # Remove this box's own draft letters (they may stick a few pixels out
        # of the box) without touching letters of neighbouring boxes.
        draft = box_mask(gray, box, config)
        r = draft.region
        mask[r.y0:r.y1, r.x0:r.x1][draft.mask == TEXT] = BACKGROUND
        new = np.zeros_like(mask)
        if fix is BoxFix.INVERT:
            result = box_mask(255 - gray, box, config)
            r = result.region
            new[r.y0:r.y1, r.x0:r.x1] = result.mask
        else:
            new = local_threshold_mask(gray, box, config)
        np.maximum(mask, np.where(new == TEXT, TEXT, BACKGROUND).astype(np.uint8), out=mask)
        write_image(test_set.mask_path(page_id), mask)
    if fix is BoxFix.TONE:
        gray = read_gray(test_set.image_path(page_id))
        mask = read_gray(test_set.mask_path(page_id))
        others = [Box(*b) for i, b in enumerate(record.boxes) if i != box_index]
        write_image(test_set.mask_path(page_id), remove_tone(gray, mask, box, others, config))
    if fix is BoxFix.MANUAL:
        if box_index not in review.flagged:
            review.flagged.append(box_index)
    elif box_index in review.flagged:
        review.flagged.remove(box_index)
    if not review.flagged and review.status is ReviewStatus.DRAFT:
        review.status = ReviewStatus.CHECKED
