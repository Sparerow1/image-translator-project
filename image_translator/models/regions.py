"""Per-region data carried between pipeline stages.

A ``TextRegion`` flows detect -> crop -> ocr -> translate, accumulating an
``OCRResult`` then a ``TranslationResult``. Furigana sub-regions ride along on
the main region and are filtered out at crop time (``PLAN.md`` furigana
handling; ``python-backend`` "implement this filter in crop").
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .enums import Orientation, RegionKind
from .geometry import BBox

MIN_MASK_PIXELS = 8
"""Fewest pixel-mask pixels for a box to count as "has text ink".

With fewer (noise, or a box the user drew over empty art) the whole box is
erased; our own detector drops such boxes instead.
"""


@dataclass(frozen=True, slots=True)
class TextRegion:
    """A detected text region on a page.

    Attributes:
        id: Stable per-page identifier (assigned by the detector).
        bbox: Region bounding box in source-image pixels.
        orientation: Text direction, trusted from the detector.
        kind: Dialogue vs. SFX (initial guess; user can override in review).
        confidence: Detector confidence in ``[0, 1]``.
        furigana_regions: Smaller secondary vertical columns (Manga) to strip
            before OCR. Empty for non-Manga / non-vertical regions.
        polygon: Optional finer mask polygon for restoration; falls back to bbox.
    """

    id: int
    bbox: BBox
    orientation: Orientation = Orientation.HORIZONTAL
    kind: RegionKind = RegionKind.DIALOGUE
    confidence: float = 1.0
    furigana_regions: tuple[BBox, ...] = ()
    polygon: tuple[tuple[float, float], ...] | None = None

    def with_kind(self, kind: RegionKind) -> TextRegion:
        """Return a copy with a different :class:`RegionKind` (review override)."""
        return replace(self, kind=kind)

    def with_bbox(self, bbox: BBox) -> TextRegion:
        """Return a copy with an adjusted bounding box (review drag-resize)."""
        return replace(self, bbox=bbox)


@dataclass(frozen=True, slots=True)
class RegionCrop:
    """A cropped region image ready for OCR.

    Attributes:
        region_id: The :class:`TextRegion` this crop came from.
        image: Cropped (and optionally rotated/normalized) PIL image.
        orientation: Orientation carried from the region.
        is_furigana: Always ``False`` for crops fed to OCR; furigana crops are
            never produced (filtered out), but the flag documents the contract
            for tests asserting furigana exclusion.
    """

    region_id: int
    image: object  # PIL.Image.Image — kept as object to avoid a hard import here
    orientation: Orientation = Orientation.HORIZONTAL
    is_furigana: bool = False


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Recognized text for one region."""

    text: str
    confidence: float = 1.0
    stripped_furigana: int = 0  # count of furigana sub-regions removed


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """A single translation pass output."""

    text: str
    confidence: float = 1.0
    glossary_terms_used: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TranslatedRegion:
    """A region carried through detection, OCR, and translation.

    This is the unit the Review UI edits and the typeset stage consumes.
    """

    region: TextRegion
    ocr: OCRResult
    translation: TranslationResult
    target_lang: str
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()

    @property
    def region_id(self) -> int:
        """Convenience accessor for the underlying region id."""
        return self.region.id

    def flagged(self, *reasons: str) -> TranslatedRegion:
        """Return a copy marked ``needs_review`` with the given reasons appended."""
        return replace(
            self,
            needs_review=True,
            review_reasons=self.review_reasons + tuple(reasons),
        )


@dataclass(slots=True)
class Page:
    """One source image plus its accumulated regions through the pipeline.

    ``text_mask`` is the detector's pixel text mask for the page (``uint8``
    ``(H, W)`` numpy array, 255 = text ink) when the detector provides one
    (CTD); ``None`` otherwise. Restoration uses it to erase only text ink.
    """

    index: int
    image_path: object  # pathlib.Path
    regions: list[TextRegion] = field(default_factory=list)
    crops: list[RegionCrop] = field(default_factory=list)
    translated: list[TranslatedRegion] = field(default_factory=list)
    text_mask: object | None = None  # numpy.ndarray; object avoids a hard import
