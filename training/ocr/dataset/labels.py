"""One spelling per symbol for OCR training labels.

Manga109's annotators typed the same printed mark in different ways (``…``,
``･･･``, ``・・・``, ``...``). A model can't learn which one to write, so the
labels are folded to one form each. Words are never changed.
"""

from __future__ import annotations

import re
import unicodedata

_VOICING_MARK = "゛"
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
# NFKC would turn a lone ゛ or ゜ into a space plus a combining mark.
_LONE_MARKS = re.compile("([゛゜])")
_COMBINING = str.maketrans({"\u3099": "゛", "\u309a": "゜"})
# "OH MY", "OH! MY", "5 PM", "Act 13", but not "え? 2人".
_LATIN_GAP = re.compile(
    r"(?:(?<=[A-Za-z0-9])|(?<=[A-Za-z][,.!?]))\s+(?=[A-Za-z])|(?<=[A-Za-z])\s+(?=[0-9])")
# A long vowel typed as a dash: nothing else can stand before a small っ.
_LONG_VOWEL = re.compile(r"(?<=[ぁ-んァ-ヶ])―(?=[っッ])")


def normalize_label(text: str) -> str:
    """Return ``text`` with one spelling per symbol and no layout whitespace.

    Line breaks and spaces are dropped, except between plain Latin words (so
    not in "ROCK & ROLL", "OH!! MY" or between digits). Full-width
    letters and digits become ASCII; any run of dots becomes one ``…``.
    """
    parts = _LONE_MARKS.split(_HALF_MARK.sub(_VOICING_MARK, text))
    value = "".join(part if _LONE_MARKS.fullmatch(part) else unicodedata.normalize("NFKC", part)
                    for part in parts)
    value = value.translate(_COMBINING).translate(_FOLD)
    value = _LATIN_GAP.sub("\0", value.strip())
    value = "".join(value.split()).replace("\0", " ")
    value = _DOTS.sub("…", value)
    value = _DASHES.sub("―", value)
    return _LONG_VOWEL.sub("ー", value)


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
