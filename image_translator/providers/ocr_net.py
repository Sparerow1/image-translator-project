"""Block preparation and characters of our own OCR model (NumPy + OpenCV).

Used by :class:`~image_translator.providers.ocr.InksightOCRProvider` in the app and by
``training/ocr`` (PyTorch), so a block is read the same way in both. Needs no torch.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np

STRIDE = 16
"""The network's picture sides must be multiples of this."""
ENLARGE = 2.0
"""Page letters are only about 20 px high."""
MAX_AREA = 384 * 384
MAX_SIDE = 768
MIN_SIDE = 32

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


def prepared_size(width: int, height: int) -> tuple[int, int]:
    """Width and height a ``width`` x ``height`` block is resized to, keeping its shape."""
    scale = min(ENLARGE, math.sqrt(MAX_AREA / (width * height)), MAX_SIDE / max(width, height))
    return max(MIN_SIDE, round(width * scale)), max(MIN_SIDE, round(height * scale))


def prepare(gray: np.ndarray) -> np.ndarray:
    """Resize a grayscale block for the network."""
    size = prepared_size(gray.shape[1], gray.shape[0])
    shrink = size[0] * size[1] < gray.size
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def pad(image: np.ndarray) -> np.ndarray:
    """Add white right and below until both sides are multiples of :data:`STRIDE`."""
    height, width = image.shape
    return np.pad(image, ((0, -height % STRIDE), (0, -width % STRIDE)), constant_values=255)
