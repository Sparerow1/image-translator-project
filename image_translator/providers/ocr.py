"""OCR providers (upstream MangaOCR + a deterministic fake).

MangaOCR (Manga109-s pretrained) is the only real recognizer: it reads
vertical and horizontal Japanese manga text natively. It lazy-loads its
weights on first call.
"""

from __future__ import annotations

import logging
import re
import unicodedata

from ..errors import ProviderUnavailableError
from ..models.regions import OCRResult, RegionCrop

logger = logging.getLogger(__name__)


def canonicalize_ocr_punctuation(text: str) -> str:
    """Normalize punctuation variants commonly produced by OCR engines."""

    value = unicodedata.normalize("NFKC", text).strip()
    value = value.replace("‐", "-").replace("‑", "-").replace("‒", "-")
    value = value.replace("–", "-").replace("—", "-").replace("―", "-")
    value = value.replace("─", "-").replace("━", "-")
    value = value.replace("〜", "~").replace("～", "~")
    value = value.replace("“", '"').replace("”", '"').replace("〝", '"').replace("〟", '"')
    value = value.replace("‘", "'").replace("’", "'")
    value = re.sub(r"-{2,}", "-", value)
    value = re.sub(r"~{2,}", "~", value)
    value = re.sub(r"!{2,}", "!", value)
    value = re.sub(r"\?{2,}", "?", value)
    return value


def _ocr_result(text: str, *, confidence: float, stripped_furigana: int = 0) -> OCRResult:
    """Build an OCR result with shared lightweight output postprocessing."""

    return OCRResult(
        text=canonicalize_ocr_punctuation(text),
        confidence=confidence,
        stripped_furigana=stripped_furigana,
    )


class MangaOCRProvider:
    """kha-white MangaOCR (default; Manga109-s pretrained).

    Reads vertical and horizontal manga text natively, so crops must **not** be
    pre-rotated (``handles_vertical = True``).
    """

    model_id = "manga_ocr"
    handles_vertical = True

    def __init__(self, *, device: str = "cpu") -> None:
        self.device = device
        self._engine = None

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:  # pragma: no cover - requires manga-ocr + torch + weights
            from manga_ocr import MangaOcr

            self._engine = MangaOcr()
        except ImportError as exc:
            raise ProviderUnavailableError(
                "MangaOCR requires the 'manga-ocr' package. "
                "Install 'image-translator[ocr-manga]'."
            ) from exc

    def recognize(self, crop: RegionCrop) -> OCRResult:
        self._ensure_loaded()
        text = self._engine(crop.image)  # type: ignore[misc]  # pragma: no cover
        return _ocr_result(text, confidence=1.0)


class FakeOCRProvider:
    """Deterministic OCR for tests; maps region id -> text via a lookup table."""

    model_id = "fake_ocr"

    def __init__(self, text_by_region: dict[int, str] | None = None, *,
                 default_text: str = "テキスト") -> None:
        self._text = text_by_region or {}
        self._default = default_text

    def recognize(self, crop: RegionCrop) -> OCRResult:
        text = self._text.get(crop.region_id, self._default)
        return _ocr_result(text, confidence=0.95)
