"""Provider protocols for the swappable pipeline stages.

Every concrete detector / OCR / restorer implements exactly one of these
protocols and is created through the :class:`~image_translator.registry.ModelRegistry`,
never imported directly by the orchestrator (``python-backend``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..models.regions import OCRResult, RegionCrop, TextRegion

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image


@runtime_checkable
class TextDetector(Protocol):
    """Finds text regions on a page image."""

    def detect(self, image: Image) -> list[TextRegion]:
        """Return detected regions in reading order where possible."""
        ...


@runtime_checkable
class MaskingTextDetector(TextDetector, Protocol):
    """A detector that also returns a pixel-level text mask for the page.

    Optional: the orchestrator uses :meth:`detect_with_mask` when a detector
    has it, so restoration can erase only text ink. Detectors without it get
    box-shaped erasing.
    """

    def detect_with_mask(self, image: Image) -> tuple[list[TextRegion], np.ndarray]:
        """Return ``(regions, mask)``; ``mask`` is ``uint8`` ``(H, W)``, 255 = text."""
        ...


@runtime_checkable
class OCRProvider(Protocol):
    """Recognizes text in a single cropped region."""

    def recognize(self, crop: RegionCrop) -> OCRResult:
        """Return the recognized text and confidence for ``crop``."""
        ...


@runtime_checkable
class Restorer(Protocol):
    """Inpaints (clears) text out of bubble regions using a mask."""

    def inpaint(self, image: Image, mask: Image) -> Image:
        """Return ``image`` with masked text regions cleanly removed."""
        ...
