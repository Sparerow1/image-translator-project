"""Book-level train/val/test splits.

Splitting by book (not by page) keeps pages of one book, with its art style
and lettering, out of more than one split, so test scores aren't inflated
(D9, D10).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_SEED = 109


@dataclass(frozen=True, slots=True)
class Splits:
    """Book titles per split."""

    train: list[str]
    val: list[str]
    test: list[str]
    seed: int = DEFAULT_SEED

    def split_of(self, book: str) -> str:
        """Return ``"train"``, ``"val"`` or ``"test"`` for ``book``.

        Raises:
            KeyError: if ``book`` is in no split.
        """
        for name in ("train", "val", "test"):
            if book in getattr(self, name):
                return name
        raise KeyError(book)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Splits:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def make_splits(books: list[str], *, val_count: int = 11, test_count: int = 11,
                seed: int = DEFAULT_SEED) -> Splits:
    """Shuffle ``books`` with ``seed`` and cut them into train/val/test.

    The result depends only on the set of titles and the seed, not on their
    input order.

    Raises:
        ValueError: if there aren't enough books for a non-empty train split.
    """
    if val_count < 0 or test_count < 0 or len(books) <= val_count + test_count:
        raise ValueError(
            f"{len(books)} books is too few for {val_count} val + {test_count} test")
    shuffled = sorted(set(books))
    random.Random(seed).shuffle(shuffled)
    test = sorted(shuffled[:test_count])
    val = sorted(shuffled[test_count:test_count + val_count])
    train = sorted(shuffled[test_count + val_count:])
    return Splits(train=train, val=val, test=test, seed=seed)
