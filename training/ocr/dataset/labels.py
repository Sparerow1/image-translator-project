"""One spelling per symbol for OCR training labels.

Manga109's annotators typed the same printed mark in different ways (``…``,
``･･･``, ``・・・``, ``...``). A model can't learn which one to write, so the
labels are folded to one form each. Words are never changed.
"""

from __future__ import annotations

import re
import unicodedata

_VOICING_MARK = "゛"  # NFKC would turn it into a space plus a combining mark.
_FOLD = str.maketrans({
    **dict.fromkeys("･•", "・"),
    **dict.fromkeys("~～〰∼", "〜"),
    **dict.fromkeys("─—━–", "―"),
    **dict.fromkeys("“”〝〟＂", '"'),
    **dict.fromkeys("‘’＇", "'"),
    **dict.fromkeys("♥❤", "♡"),
    **dict.fromkeys("◯〇", "○"),
    "✕": "×",
})
# A half-width mark after full-width kana; after half-width kana NFKC joins the two.
_HALF_MARK = re.compile(r"(?<![ｦ-ﾝ])ﾞ")
_DOTS = re.compile(r"[・.…‥]{2,}|[…‥]")
_DASHES = re.compile(r"―{2,}")
_LATIN_GAP = re.compile(r"(?<=[!-~])\s+(?=[!-~])")


def normalize_label(text: str) -> str:
    """Return ``text`` with one spelling per symbol and no layout whitespace.

    Line breaks and spaces are dropped, except between Latin words. Full-width
    letters and digits become ASCII; any run of dots becomes one ``…``.
    """
    # Before NFKC, which would split "…" into dots and drop the lone voicing mark.
    parts = _HALF_MARK.sub(_VOICING_MARK, text).split(_VOICING_MARK)
    value = _VOICING_MARK.join(
        unicodedata.normalize("NFKC", part.translate(_FOLD)) for part in parts)
    value = value.translate(_FOLD)
    value = _DOTS.sub("…", value)
    value = _DASHES.sub("―", value)
    value = _LATIN_GAP.sub("\0", value.strip())
    return "".join(value.split()).replace("\0", " ")


def spoken(text: str) -> str:
    """Return only letters and digits, without ``ー``: what two readings must share."""
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(c)[0] in "LN" and c != "ー")


def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between two strings."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]
