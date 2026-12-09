"""Provider implementations for each swappable pipeline stage."""

from __future__ import annotations

from .base import OCRProvider, Restorer, TextDetector
from .detection import CTDDetector, FakeDetector, OpenCVDetector
from .ocr import FakeOCRProvider, MangaOCRProvider
from .restoration import (
    AOTRestorer,
    FakeRestorer,
    LaMaMPERestorer,
    LaMaRestorer,
    OpenCVInpaintRestorer,
)

__all__ = [
    "AOTRestorer",
    "CTDDetector",
    "FakeDetector",
    "FakeOCRProvider",
    "FakeRestorer",
    "LaMaMPERestorer",
    "LaMaRestorer",
    "MangaOCRProvider",
    "OCRProvider",
    "OpenCVDetector",
    "OpenCVInpaintRestorer",
    "Restorer",
    "TextDetector",
]
