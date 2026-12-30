"""The text that drawn OCR blocks show.

Three sources, all allowed for training (D13, "Text sources"):

- **Aozora Bunko** (``aozorabunko-clean``): modern-spelling works out of copyright;
- **Tatoeba**: short everyday sentences (CC BY 2.0 FR);
- **Manga109**: our own cleaned training labels, redrawn in other fonts.

Everything goes through :func:`~training.ocr.dataset.labels.normalize_label`, so drawn
and real blocks spell each symbol the same way.
"""

from __future__ import annotations

import bz2
import gzip
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from ..dataset.labels import normalize_label

RARE_BELOW = 50
"""Characters seen fewer times than this in Manga109's labels get extra blocks."""
LINES_PER_RARE = 40
MAX_SENTENCE = 60
_SENTENCE_END = re.compile(r"(?<=[。!?！？])|\n")
_QUOTES = "「」『』 \u3000"
_CHUNK_DOCS = 64

#: What replaces a sentence's full stop: manga rarely prints one.
ENDINGS = (("", 50), ("…", 16), ("!", 14), ("?", 6), ("!!", 4), ("!?", 3), ("っ", 2),
           ("ー", 1), ("〜", 2), ("。", 2), ("♡", 1), ("♪", 1))


def is_kanji(char: str) -> bool:
    """Whether ``char`` is a kanji (or the repeat mark ``々``)."""
    return "\u4e00" <= char <= "\u9fff" or char == "々"


def _is_kana(char: str) -> bool:
    return "\u3041" <= char <= "\u3096" or "\u30a1" <= char <= "\u30fa"


def common_kanji() -> frozenset[str]:
    """The 2,965 kanji of JIS X 0208 level 1, Japan's everyday set."""
    chars = set()
    for row in range(16, 48):
        for cell in range(1, 95):
            try:
                chars.add(bytes((row + 0xA0, cell + 0xA0)).decode("euc_jp"))
            except UnicodeDecodeError:
                continue
    return frozenset(chars)


def read_aozora(path: Path) -> Iterator[str]:
    """Yield the text of each modern-spelling work that is out of copyright."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            work = json.loads(line)
            meta = work["meta"]
            if (meta["文字遣い種別"] == "新字新仮名" and meta["作品著作権フラグ"] == "なし"
                    and meta["人物著作権フラグ"] == "なし"):
                yield work["text"]


def read_tatoeba(path: Path) -> Iterator[str]:
    """Yield each sentence of a Tatoeba per-language export."""
    with bz2.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            yield line.rstrip("\n").split("\t")[2]


def read_labels(path: Path) -> list[str]:
    """The texts of the cleaned Manga109 blocks that are kept for training."""
    with path.open(encoding="utf-8") as file:
        blocks = map(json.loads, file)
        return [block["text"] for block in blocks if block["verdict"] == "keep"]


def sentences(text: str) -> list[str]:
    """Split ``text`` into normalized sentences without quotes around them."""
    found = []
    for part in _SENTENCE_END.split(text):
        sentence = normalize_label(part.strip(_QUOTES))
        if 2 <= len(sentence) <= MAX_SENTENCE and any(map(_is_kana, sentence)):
            found.append(sentence)
    return found


def _sentences_of(texts: list[str]) -> list[str]:
    return [sentence for text in texts for sentence in sentences(text)]


def _all_sentences(texts: Iterable[str], workers: int) -> Iterator[str]:
    texts = iter(texts)
    if workers <= 1:
        for text in texts:
            yield from sentences(text)
        return
    with ProcessPoolExecutor(workers) as pool:
        # A few chunks at a time: ``map`` alone would read the whole source into memory.
        while chunks := [c for _ in range(workers * 2) if (c := list(islice(texts, _CHUNK_DOCS)))]:
            for found in pool.map(_sentences_of, chunks):
                yield from found


class _Reservoir:
    """A uniform random sample of a stream."""

    def __init__(self, size: int, rng: random.Random) -> None:
        self.items: list[str] = []
        self._size, self._rng, self._seen = size, rng, 0

    def add(self, item: str) -> None:
        self._seen += 1
        if len(self.items) < self._size:
            self.items.append(item)
        elif (slot := int(self._rng.random() * self._seen)) < self._size:
            self.items[slot] = item


@dataclass(slots=True)
class Corpus:
    """The text collection.

    Attributes:
        lines: Sentences by source (``manga109``, ``aozora``, ``tatoeba``).
        rare: Every rare character, with sentences that contain it (may be none).
        lengths: Text lengths of real blocks, to draw blocks as long as real ones.
        charset: Every character a block may show.
    """

    lines: dict[str, list[str]]
    rare: dict[str, list[str]]
    lengths: list[int]
    charset: frozenset[str] = field(default_factory=frozenset)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"lines": self.lines, "rare": self.rare, "lengths": self.lengths,
                "charset": "".join(sorted(self.charset))}
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        partial.replace(path)

    @classmethod
    def load(cls, path: Path) -> Corpus:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["lines"], data["rare"], data["lengths"], frozenset(data["charset"]))


def build_corpus(labels: list[str], sources: dict[str, Iterable[str]], drawable: frozenset[str],
                 *, max_lines: int = 400_000, workers: int = 1, seed: int = 0) -> Corpus:
    """Collect sentences and find some for every rare character.

    Args:
        labels: Cleaned Manga109 training texts. They set the character counts and lengths.
        sources: Raw texts by source name.
        drawable: Characters at least one font has. Others are left out of the charset.
        max_lines: Random sentences kept per source. Those for rare characters come on top.
    """
    rng = random.Random(seed)
    counts = Counter("".join(labels))
    charset = (frozenset(counts) | common_kanji()) & (drawable | {" "})
    rare = {char: _Reservoir(LINES_PER_RARE, rng) for char in sorted(charset)
            if counts[char] < RARE_BELOW and not char.isspace()}
    wanted = frozenset(rare)
    lines = {"manga109": [text for text in labels if charset.issuperset(text)]}
    for name, texts in sources.items():
        kept = _Reservoir(max_lines, rng)
        for sentence in _all_sentences(texts, workers):
            chars = set(sentence)
            if not chars <= charset:
                continue
            kept.add(sentence)
            for char in sorted(chars & wanted):
                rare[char].add(sentence)
        lines[name] = kept.items
    return Corpus(lines, {char: found.items for char, found in rare.items()},
                  [len(text) for text in labels], charset)


def to_manga(sentence: str, length: int, rng: random.Random, must_have: str = "") -> str:
    """Make ``sentence`` read like a speech bubble of about ``length`` characters.

    Whole phrases (between ``、``) are kept while they fit; a first phrase that is too
    long is cut. Most ``、`` and full stops go, and the end may get ``!``, ``…`` and so on.
    ``must_have``, if given, is a character of the sentence that stays in.
    """
    body = sentence.rstrip("。!?…")
    ending = sentence[len(body):].replace("。", "")
    phrases = [p for p in body.split("、") if p] or [body]
    first = rng.randrange(len(phrases))
    if must_have:
        first = next((i for i, p in enumerate(phrases) if must_have in p), first)
    text = phrases[first]
    if len(text) > length:
        at = text.find(must_have) if must_have else 0
        start = max(0, min(at - rng.randrange(length), len(text) - length)) if at > 0 else 0
        if start + length < len(text):  # Cut inside a phrase: it goes on in the next bubble.
            return normalize_label(text[start:start + length] + rng.choice(("", "", "", "…")))
        text = text[start:]
    else:
        for phrase in phrases[first + 1:]:
            if len(text) + len(phrase) > 1.4 * length:
                ending = ""
                break
            text += ("、" if rng.random() < 0.1 else "") + phrase
    if not ending:
        ending = rng.choices([e for e, _ in ENDINGS], [w for _, w in ENDINGS])[0]
    return normalize_label(text + ending)
