"""How well blocks were read. The same measure for our model and for MangaOCR."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from ..dataset.labels import edit_distance


def letters(text: str) -> str:
    """Letters and digits only (``ー`` counts): how dots and marks are typed varies too much."""
    return "".join(char for char in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(char)[0] in "LN")


def score_readings(readings: Sequence[str], labels: Sequence[str]) -> dict[str, float]:
    """Compare readings with their labels.

    Returns:
        ``cer``: wrong characters as a share of all, a block counting at most as fully wrong;
        ``exact``: share of blocks without any error; ``mostly_wrong``: share with more than
        half of the characters wrong (often invented text); ``blocks`` and ``characters``
        compared (blocks without letters are left out).
    """
    wrong = total = exact = bad = blocks = 0
    for reading, label in zip(readings, labels, strict=True):
        truth = letters(label)
        if not truth:
            continue
        errors = min(edit_distance(letters(reading), truth), len(truth))
        wrong, total, blocks = wrong + errors, total + len(truth), blocks + 1
        exact += errors == 0
        bad += errors > 0.5 * len(truth)
    if not blocks:
        raise ValueError("No block with letters to score")
    return {"cer": wrong / total, "exact": exact / blocks, "mostly_wrong": bad / blocks,
            "blocks": blocks, "characters": total}
