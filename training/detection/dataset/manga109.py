"""Read Manga109 (v2026 layout) text annotations.

Layout expected under ``root``::

    books.txt                     # one book title per line
    annotations/<Book>.xml        # <page index width height> with <text xmin..>
    images/<Book>/<index:03d>.jpg

Only ``<text>`` elements are read: they cover dialogue, thoughts and
narration. COO sound effects are not used (D10: dialogue only).
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


class Manga109Error(RuntimeError):
    """The dataset folder is missing or not in the expected layout."""


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned box in pixel coordinates, ``x1``/``y1`` exclusive."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass(frozen=True, slots=True)
class TextBox:
    """One annotated text block and its transcription."""

    box: Box
    text: str


@dataclass(frozen=True, slots=True)
class SpreadAnnotation:
    """One Manga109 image (usually a two-page spread) and its text boxes."""

    book: str
    index: int
    width: int
    height: int
    image_path: Path
    texts: list[TextBox] = field(default_factory=list)


def read_books(root: Path) -> list[str]:
    """Return the book titles listed in ``books.txt`` (in file order).

    Raises:
        Manga109Error: if ``root`` has no ``books.txt``.
    """
    books_file = root / "books.txt"
    if not books_file.is_file():
        raise Manga109Error(f"Not a Manga109 folder (no books.txt): {root}")
    return [line.strip() for line in books_file.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_book(root: Path, book: str) -> list[SpreadAnnotation]:
    """Parse ``annotations/<book>.xml`` into one entry per image.

    Boxes are clipped to the image and empty boxes are dropped.

    Raises:
        Manga109Error: if the annotation file is missing or malformed.
    """
    xml_path = root / "annotations" / f"{book}.xml"
    try:
        tree = ET.parse(xml_path)
    except (OSError, ET.ParseError) as exc:
        raise Manga109Error(f"Cannot read annotations for {book}: {exc}") from exc
    spreads = []
    for page in tree.iter("page"):
        index = int(page.get("index", "0"))
        width, height = int(page.get("width", "0")), int(page.get("height", "0"))
        texts = []
        for element in page.iter("text"):
            box = Box(
                max(0, int(element.get("xmin", "0"))),
                max(0, int(element.get("ymin", "0"))),
                min(width, int(element.get("xmax", "0"))),
                min(height, int(element.get("ymax", "0"))),
            )
            if box.width > 0 and box.height > 0:
                texts.append(TextBox(box, (element.text or "").strip()))
        spreads.append(SpreadAnnotation(
            book=book, index=index, width=width, height=height,
            image_path=root / "images" / book / f"{index:03d}.jpg", texts=texts,
        ))
    return spreads


def iter_spreads(root: Path, books: list[str] | None = None) -> Iterator[SpreadAnnotation]:
    """Yield every annotated image of ``books`` (default: all books)."""
    for book in books if books is not None else read_books(root):
        yield from read_book(root, book)
