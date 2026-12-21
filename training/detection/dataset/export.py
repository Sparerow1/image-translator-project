"""Export Manga109 into detector training data: pages, masks and labels.

Output layout under ``out``::

    splits.json
    manga109/<split>/images/<id>.jpg     # grayscale page
    manga109/<split>/masks/<id>.png      # 0 = background, 255 = text, 128 = ignore
    manga109/<split>/labels.jsonl        # one PageRecord per line
    manga109/summary.json                # counts per split, pass rate

``<id>`` is ``<book>__<index:03d>_<side>``, unique across books. Pages
without text are kept: they teach the model where text is *not*.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .automask import AutoMaskConfig, MaskStatus, page_mask
from .manga109 import SpreadAnnotation, read_book, read_books
from .pages import PageCut, cut_spread
from .splits import Splits, make_splits

logger = logging.getLogger(__name__)

JPEG_QUALITY = 95


class ExportError(RuntimeError):
    """An image could not be read or written."""


@dataclass(slots=True)
class PageRecord:
    """One exported page, as stored in ``labels.jsonl``.

    ``image`` and ``mask`` are relative to the split folder. ``box_status``
    lines up with ``boxes``: ``"pass"`` boxes have letters in the mask,
    ``"fail"`` boxes are ``IGNORE`` there.
    """

    id: str
    image: str
    mask: str
    source: str
    width: int
    height: int
    boxes: list[list[int]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    box_status: list[str] = field(default_factory=list)
    book: str = ""
    index: int = -1
    side: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> PageRecord:
        return cls(**json.loads(line))


def page_id(book: str, index: int, side: str) -> str:
    """Return the unique, file-name-safe id of one page."""
    return f"{book}__{index:03d}_{side}"


def read_gray(path: Path) -> np.ndarray:
    """Read an image as ``uint8`` grayscale.

    Raises:
        ExportError: if the file is missing or unreadable.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ExportError(f"Cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    """Write ``image`` (JPEG for ``.jpg``, lossless PNG otherwise).

    Raises:
        ExportError: if writing fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), image, params):
        raise ExportError(f"Cannot write image: {path}")


def export_page(gray_spread: np.ndarray, spread: SpreadAnnotation, page: PageCut,
                split_dir: Path, config: AutoMaskConfig | None = None, *,
                keep_failed: bool = False) -> PageRecord:
    """Cut one page out of a spread, build its mask and write both files."""
    gray = gray_spread[:, page.x_offset:page.x_offset + page.width]
    boxes = [text.box for text in page.texts]
    mask, results = page_mask(gray, boxes, page.ignore, config, keep_failed=keep_failed)
    pid = page_id(spread.book, spread.index, page.side)
    record = PageRecord(
        id=pid, image=f"images/{pid}.jpg", mask=f"masks/{pid}.png", source="manga109",
        width=page.width, height=page.height,
        boxes=[box.as_list() for box in boxes],
        texts=[text.text for text in page.texts],
        box_status=[result.status.value for result in results],
        book=spread.book, index=spread.index, side=page.side,
    )
    write_image(split_dir / record.image, gray)
    write_image(split_dir / record.mask, mask)
    return record


def export_book(root: Path, book: str, split_dir: Path,
                config: AutoMaskConfig | None = None) -> list[PageRecord]:
    """Export every page of one book. Unreadable images are skipped with a warning."""
    records = []
    for spread in read_book(root, book):
        if not spread.image_path.is_file():
            # Some books annotate a last page that has no image; it is empty.
            log = logger.warning if spread.texts else logger.debug
            log("Skipping %s #%d: no image file", book, spread.index)
            continue
        try:
            gray = read_gray(spread.image_path)
        except ExportError as exc:
            logger.warning("Skipping %s #%d: %s", book, spread.index, exc)
            continue
        if gray.shape != (spread.height, spread.width):
            logger.warning("Skipping %s #%d: image is %s, annotation says %dx%d",
                           book, spread.index, gray.shape, spread.width, spread.height)
            continue
        for page in cut_spread(spread):
            records.append(export_page(gray, spread, page, split_dir, config))
    return records


def _export_book_job(args: tuple[Path, str, Path]) -> list[PageRecord]:
    return export_book(*args)


def export_manga109(root: Path, out: Path, *, splits: Splits | None = None,
                    books: list[str] | None = None, workers: int = 1) -> dict:
    """Export the whole dataset (or ``books``) into ``out``.

    Splits are read from ``out/splits.json`` when present (so re-exports and
    the test set reuse them), else made from all books and saved there. An
    existing ``labels.jsonl`` is merged: records of books exported this time
    are replaced, the others kept.

    Returns:
        The summary dict also written to ``manga109/summary.json``.
    """
    splits_path = out / "splits.json"
    if splits is None:
        splits = Splits.load(splits_path) if splits_path.is_file() \
            else make_splits(read_books(root))
    splits.save(splits_path)
    wanted = books if books is not None else read_books(root)
    jobs = [(root, book, out / "manga109" / splits.split_of(book)) for book in wanted]
    by_split: dict[str, list[PageRecord]] = {"train": [], "val": [], "test": []}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_export_book_job, jobs))
    else:
        results = [_export_book_job(job) for job in jobs]
    for (_, book, _), records in zip(jobs, results, strict=True):
        by_split[splits.split_of(book)].extend(records)
        logger.info("Exported %s: %d pages", book, len(records))
    summary: dict = {}
    for name, records in by_split.items():
        split_dir = out / "manga109" / name
        labels = split_dir / "labels.jsonl"
        if labels.is_file():
            # Merge: keep records of books not re-exported this time, so a
            # partial export (``books=``) never drops the rest of the split.
            redone = {book for _, book, _ in jobs}
            records = [r for r in read_labels(labels) if r.book not in redone] + records
        if not records:
            continue
        split_dir.mkdir(parents=True, exist_ok=True)
        records.sort(key=lambda record: record.id)
        (split_dir / "labels.jsonl").write_text(
            "".join(record.to_json() + "\n" for record in records), encoding="utf-8")
        status = Counter(s for record in records for s in record.box_status)
        boxes = sum(status.values())
        summary[name] = {
            "pages": len(records),
            "boxes": boxes,
            "boxes_pass": status[MaskStatus.PASS.value],
            "pass_rate": round(status[MaskStatus.PASS.value] / boxes, 4) if boxes else 0.0,
        }
    (out / "manga109").mkdir(parents=True, exist_ok=True)
    (out / "manga109" / "summary.json").write_text(json.dumps(summary, indent=2),
                                                    encoding="utf-8")
    return summary


def read_labels(path: Path) -> list[PageRecord]:
    """Read a ``labels.jsonl`` file."""
    return [PageRecord.from_json(line)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
