"""Provider implementations for each swappable pipeline stage."""

from __future__ import annotations

from .base import MaskingTextDetector, OCRProvider, Restorer, TextDetector
from .detection import CTDDetector, FakeDetector, OpenCVDetector
from .ocr import FakeOCRProvider, MangaOCRProvider
from .restoration import (
    FakeRestorer,
    LaMaMangaRestorer,
    OpenCVInpaintRestorer,
)

__all__ = [
    "CTDDetector",
    "FakeDetector",
    "FakeOCRProvider",
    "FakeRestorer",
    "LaMaMangaRestorer",
    "MaskingTextDetector",
    "MangaOCRProvider",
    "OCRProvider",
    "OpenCVDetector",
    "OpenCVInpaintRestorer",
    "Restorer",
    "TextDetector",
]
