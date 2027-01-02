"""Provider implementations for each swappable pipeline stage."""

from __future__ import annotations

from .base import MaskingTextDetector, OCRProvider, Restorer, TextDetector
from .detection import CTDDetector, DetV4Detector, FakeDetector, OpenCVDetector
from .ocr import FakeOCRProvider, InksightOCRProvider, MangaOCRProvider
from .restoration import (
    FakeRestorer,
    LaMaMangaRestorer,
    OpenCVInpaintRestorer,
)

__all__ = [
    "CTDDetector",
    "DetV4Detector",
    "FakeDetector",
    "FakeOCRProvider",
    "FakeRestorer",
    "LaMaMangaRestorer",
    "MaskingTextDetector",
    "InksightOCRProvider",
    "MangaOCRProvider",
    "OCRProvider",
    "OpenCVDetector",
    "OpenCVInpaintRestorer",
    "Restorer",
    "TextDetector",
]
