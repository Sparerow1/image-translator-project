"""Manga109 COO sound-effect outlines, as boxes per exported page (D10).

The COO annotations (``annotations_COO/<book>.xml`` in the Manga109
release) outline every onomatopoeia with a polygon. The detector is trained
on dialogue only, so sound effects stay background; these boxes let
:mod:`training.detection.train.hints` keep a sound effect out of the "don't know" regions.

The release can be read from its folder or straight from its ``.zip``.
Polygons are reduced to their bounding box and cut into single pages the
same way as text boxes (:mod:`training.detection.dataset.pages`).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path

from .export import page_id
from .manga109 import Box, Manga109Error

COO_FOLDER = "annotations_COO"


def _polygon_box(element: ET.Element, width: int, height: int) -> Box | None:
    xs = [int(float(v)) for k, v in element.attrib.items() if k.startswith("x") and k[1:].isdigit()]
    ys = [int(float(v)) for k, v in element.attrib.items() if k.startswith("y") and k[1:].isdigit()]
    if not xs or not ys:
        return None
    box = Box(max(0, min(xs)), max(0, min(ys)), min(width, max(xs)), min(height, max(ys)))
    return box if box.width > 0 and box.height > 0 else None


def parse_coo(xml_text: str | bytes, book: str) -> dict[str, list[Box]]:
    """Sound-effect boxes per page id (``<book>__<index>_<side>``) of one book.

    Spreads wider than tall are cut at the middle into ``R`` and ``L``
    pages; a box crossing the cut goes to both sides, clipped. Pages
    without sound effects are left out.

    Raises:
        Manga109Error: if the XML is malformed.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise Manga109Error(f"Cannot read COO annotations for {book}: {exc}") from exc
    pages: dict[str, list[Box]] = {}
    for page in root.iter("page"):
        index = int(page.get("index", "0"))
        width, height = int(page.get("width", "0")), int(page.get("height", "0"))
        boxes = [b for b in (_polygon_box(e, width, height) for e in page.iter("onomatopoeia"))
                 if b is not None]
        if not boxes:
            continue
        if width <= height:
            pages[page_id(book, index, "F")] = boxes
            continue
        middle = width // 2
        for side, start, end in (("R", middle, width), ("L", 0, middle)):
            clipped = [Box(max(b.x0, start) - start, b.y0, min(b.x1, end) - start, b.y1)
                       for b in boxes if min(b.x1, end) > max(b.x0, start)]
            if clipped:
                pages[page_id(book, index, side)] = clipped
    return pages


def _coo_files(release: Path) -> Iterator[tuple[str, bytes]]:
    if release.is_file() and release.suffix.lower() == ".zip":
        with zipfile.ZipFile(release) as archive:
            for name in archive.namelist():
                parts = name.split("/")
                if len(parts) >= 2 and parts[-2] == COO_FOLDER and name.endswith(".xml"):
                    yield Path(parts[-1]).stem, archive.read(name)
        return
    folder = release / COO_FOLDER
    if not folder.is_dir():
        raise Manga109Error(f"No {COO_FOLDER} folder in {release}")
    for path in sorted(folder.glob("*.xml")):
        yield path.stem, path.read_bytes()


def read_sfx_boxes(release: Path, books: set[str] | None = None) -> dict[str, list[Box]]:
    """Sound-effect boxes per page id for ``books`` (default: all) of a release.

    Args:
        release: The Manga109 release folder or its ``.zip``.
        books: Only these book titles.

    Raises:
        Manga109Error: if the release has no COO annotations or one is malformed.
    """
    pages: dict[str, list[Box]] = {}
    found = False
    for book, data in _coo_files(release):
        found = True
        if books is None or book in books:
            pages.update(parse_coo(data, book))
    if not found:
        raise Manga109Error(f"No COO annotations found in {release}")
    return pages
