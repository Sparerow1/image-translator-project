"""Cut the real Manga109 blocks out of their pages, into packs (:mod:`.packs`).

Training reads thousands of blocks a second; opening a whole page for each would be far too
slow. A margin stays around the box so that training can move the box's edges.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path

from training.detection.dataset.export import PageRecord, read_gray

from .packs import PackWriter

MARGIN = 16
CROP_PACK_BLOCKS = 5000


def write_crops(root: Path, records: Sequence[PageRecord], blocks: Sequence[dict], out: Path
                ) -> Counter[str]:
    """Write the ``keep`` blocks of a split as packs.

    Args:
        root: The split's folder, which the records' image paths are relative to.
        blocks: Lines of the cleaned labels (:mod:`.clean`), grouped by page. ``text`` is the
            label; MangaOCR's reading, if there is one, goes along for comparison.

    Returns:
        Blocks written per book.

    Raises:
        FileExistsError: if ``out`` already holds packs.
    """
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    pages = {record.id: record for record in records}
    kept = [block for block in blocks if block["verdict"] == "keep"]
    counts: Counter[str] = Counter()
    for number, start in enumerate(range(0, len(kept), CROP_PACK_BLOCKS)):
        with PackWriter(out, number) as pack:
            for page_id, group in groupby(kept[start:start + CROP_PACK_BLOCKS],
                                          key=lambda block: block["page"]):
                page = read_gray(root / pages[page_id].image)
                for block in group:
                    x0, y0, x1, y1 = block["box"]
                    left, top = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
                    entry = {"text": block["text"], "box": [x0 - left, y0 - top, x1 - left,
                                                            y1 - top],
                             "page": page_id, "index": block["index"], "book": block["book"]}
                    if block.get("read") is not None:
                        entry["mangaocr"] = block["read"]
                    pack.add(page[top:y1 + MARGIN, left:x1 + MARGIN], entry)
                    counts[block["book"]] += 1
    return counts
