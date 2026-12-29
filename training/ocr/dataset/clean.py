"""Decide which Manga109 text blocks are fit for OCR training.

MangaOCR's reading of a block is a pointer, never the answer: where it
disagrees with the label, the label is usually right and the lettering is
hard (handwriting, outlines, slanted text). Such blocks are kept and marked
``hard``. A block is only dropped for a specific fault, and is set aside for
a person (``REVIEW``) when label and reading suggest missing text.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from training.detection.dataset.export import PageRecord

from .labels import edit_distance, normalize_label, spoken

MIN_SIDE_PX = 10
MIN_PX_PER_CHAR = 10.0
HARD_ERROR = 0.5
MATCH_ERROR = 0.25
MIN_MATCH_CHARS = 3
MIN_MISSING_CHARS = 3
MISSING_ERROR = 0.2


class Verdict(str, Enum):
    """What to do with a block."""

    KEEP = "keep"
    REVIEW = "review"
    DROP = "drop"


@dataclass(slots=True)
class Block:
    """One text block. ``error`` is MangaOCR's error against the label (``None`` = unread)."""

    page: str
    index: int
    book: str
    image: str
    box: list[int]
    text: str
    verdict: str = Verdict.KEEP.value
    reasons: list[str] = field(default_factory=list)
    hard: bool = False
    error: float | None = None
    read: str | None = None


def _error(read: str, label: str) -> float:
    return edit_distance(read, label) / len(label)


def _compare(block: Block) -> None:
    """Set ``error`` and ``hard`` from the block's current text and reading."""
    label = spoken(block.text)
    if block.read is None or not label:
        block.error, block.hard = None, False
        return
    block.error = round(_error(spoken(normalize_label(block.read)), label), 3)
    block.hard = block.error > HARD_ERROR


def _too_small(box: Sequence[int], text: str) -> bool:
    width, height = box[2] - box[0], box[3] - box[1]
    if min(width, height) < MIN_SIDE_PX:
        return True
    letters = len(spoken(text))  # Dots and dashes are small on the page anyway.
    return letters > 0 and math.sqrt(width * height / letters) < MIN_PX_PER_CHAR


def _missing_text(label: str, read: str) -> str | None:
    """Return a reason if one text is the start or end of a much longer other one.

    A few misread characters are allowed. Usually the box takes in part of a
    neighbouring bubble, or the label goes on beyond the box.
    """
    short, long = sorted((label, read), key=len)
    extra = len(long) - len(short)
    if len(short) < 2 or extra < MIN_MISSING_CHARS:
        return None
    limit = MISSING_ERROR * len(short)
    if short not in long and all(edit_distance(short, part) > limit
                                 for part in (long[extra:], long[:-extra])):
        return None
    return "label_shorter_than_text" if short is label else "label_longer_than_text"


def clean_page(record: PageRecord, reads: Sequence[str] | None = None) -> list[Block]:
    """Judge every block of one page.

    Args:
        record: The exported page.
        reads: MangaOCR's reading per block, or ``None`` if it wasn't run.

    Raises:
        ValueError: if ``reads`` doesn't have one entry per block.
    """
    if reads is not None and len(reads) != len(record.boxes):
        raise ValueError(f"{record.id}: {len(reads)} reads for {len(record.boxes)} blocks")
    texts = [normalize_label(text) for text in record.texts]
    letters = [spoken(text) for text in texts]
    seen: dict[tuple[int, ...], int] = {}
    blocks = []
    for i, (box, text, label) in enumerate(zip(record.boxes, texts, letters, strict=True)):
        block = Block(record.id, i, record.book, record.image, list(box), text)
        drop, review = [], []
        if not text:
            drop.append("empty")
        elif _too_small(box, text):
            drop.append("too_small")
        first = seen.setdefault(tuple(box), i) if text else i
        if first != i:
            if texts[first] == text:
                drop.append("duplicate")
            else:  # Two texts for one place: neither can be trusted.
                review.append("same_box_other_text")
                if "same_box_other_text" not in blocks[first].reasons:
                    blocks[first].reasons.append("same_box_other_text")
                if blocks[first].verdict == Verdict.KEEP.value:
                    blocks[first].verdict = Verdict.REVIEW.value
        if reads is not None:
            block.read = reads[i]
            _compare(block)
            read = spoken(normalize_label(reads[i]))
            if label:
                if block.hard and len(read) >= MIN_MATCH_CHARS and any(
                        len(other) >= MIN_MATCH_CHARS and _error(read, other) <= MATCH_ERROR
                        for j, other in enumerate(letters) if j != i and other != label):
                    review.append("reads_as_another_block")
                missing = _missing_text(label, read)
                if missing:
                    review.append(missing)
        block.reasons = drop + review
        if drop:
            block.verdict = Verdict.DROP.value
        elif review:
            block.verdict = Verdict.REVIEW.value
        blocks.append(block)
    return blocks


def read_reads(path: Path) -> dict[str, list[str]]:
    """Read ``{"page", "reads"}`` lines written by :mod:`.reader`."""
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip())
    return {row["page"]: row["reads"] for row in rows}


def apply_decisions(blocks: Iterable[Block], decisions: Mapping[str, Mapping]) -> int:
    """Apply checked answers, keyed ``"<page>#<index>"``, to the blocks in place.

    A decision is ``{"verdict": "keep" | "drop"}`` plus an optional corrected
    ``"text"``. Returns how many were applied.

    Raises:
        ValueError: if a decision names an unknown block or verdict, or keeps
            a block without text.
    """
    by_key = {f"{block.page}#{block.index}": block for block in blocks}
    for key, decision in decisions.items():
        if key not in by_key:
            raise ValueError(f"Decision for an unknown block: {key}")
        block = by_key[key]
        block.verdict = Verdict(decision.get("verdict")).value
        block.reasons.append("checked")
        if "text" in decision:
            block.text = normalize_label(decision["text"])
            _compare(block)
        if block.verdict == Verdict.KEEP.value and not block.text:
            raise ValueError(f"Decision keeps a block without text: {key}")
    return len(decisions)


def write_blocks(blocks: Iterable[Block], path: Path) -> None:
    """Write one block per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(block), ensure_ascii=False) + "\n"
                            for block in blocks), encoding="utf-8")


def summarize(blocks: Sequence[Block]) -> dict:
    """Return counts per verdict and reason, and the character coverage of kept blocks."""
    kept = [block for block in blocks if block.verdict == Verdict.KEEP.value]
    characters = Counter(c for block in kept for c in block.text)
    return {
        "blocks": len(blocks),
        "verdicts": dict(Counter(block.verdict for block in blocks)),
        "reasons": dict(Counter(reason for block in blocks for reason in block.reasons)),
        "unread": sum(block.read is None for block in blocks),
        "kept_hard": sum(block.hard for block in kept),
        "kept_characters": sum(characters.values()),
        "distinct_characters": len(characters),
        "seen_under_5_times": sum(count < 5 for count in characters.values()),
    }
