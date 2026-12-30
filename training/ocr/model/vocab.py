"""Characters ↔ token numbers."""

from __future__ import annotations

from collections.abc import Iterable

PAD, START, END, UNKNOWN = range(4)
_SPECIAL = 4


class Vocab:
    """One token per character, after the four special ones."""

    def __init__(self, chars: Iterable[str]) -> None:
        self.chars = "".join(sorted(set(chars)))
        self._ids = {char: i + _SPECIAL for i, char in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars) + _SPECIAL

    def covers(self, text: str) -> bool:
        """Whether every character of ``text`` has its own token."""
        return all(char in self._ids for char in text)

    def encode(self, text: str) -> list[int]:
        """Token numbers of ``text``, without start and end."""
        return [self._ids.get(char, UNKNOWN) for char in text]

    def decode(self, tokens: Iterable[int]) -> str:
        """Text up to the end token. An unknown character becomes ``\\ufffd``."""
        text = []
        for token in tokens:
            if token == END:
                break
            if token >= _SPECIAL:
                text.append(self.chars[token - _SPECIAL])
            elif token == UNKNOWN:
                text.append("\ufffd")
        return "".join(text)
