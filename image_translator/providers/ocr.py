"""OCR providers: our own Inksight OCR (default), MangaOCR and a deterministic fake.

Both real recognizers read vertical and horizontal Japanese manga text natively
and load their weights on the first call.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

import numpy as np

from ..errors import ModelLoadError, ProviderUnavailableError
from ..models.regions import OCRResult, RegionCrop
from .ocr_net import Vocab, pad, prepare
from .weights import INKSIGHT_OCR_ONNX, ensure_weights, is_cached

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


class InksightOCRProvider:
    """Inksight OCR, our own model (default), run with ONNX Runtime on the CPU.

    It makes about half of MangaOCR's errors (``docs/features/ocr-model-training.md``,
    "Full run") and says how sure it is of each text.

    The weights are not published yet, so :meth:`recognize` raises
    :class:`ModelLoadError` unless the file is in the model cache or the release
    package; the pipeline then falls back to MangaOCR.
    """

    model_id = "inksight_ocr"
    handles_vertical = True
    weights = INKSIGHT_OCR_ONNX

    def __init__(self, *, device: str = "cpu", cache_root: Path | None = None) -> None:
        self.device = device  # unused (runs on CPU), kept for factory uniformity
        self.cache_root = cache_root
        self._session = None
        self._vocab = Vocab("")

    @classmethod
    def is_installed(cls, cache_root: Path | None = None) -> bool:
        """Whether the weights file is there (size check only)."""
        return is_cached(cls.weights, cache_root)

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        try:
            import onnxruntime
        except ImportError as exc:
            raise ProviderUnavailableError(
                "Inksight OCR requires the 'onnxruntime' package. "
                "Install 'image-translator[ocr]'.") from exc
        path = ensure_weights(self.weights, cache_root=self.cache_root)
        try:
            session = onnxruntime.InferenceSession(str(path),
                                                   providers=["CPUExecutionProvider"])
            self._vocab = Vocab(session.get_modelmeta().custom_metadata_map["characters"])
        except Exception as exc:  # noqa: BLE001 - ONNX Runtime's errors share no base class
            raise ModelLoadError(f"Could not load Inksight OCR from {path}: {exc}") from exc
        self._session = session

    def recognize(self, crop: RegionCrop) -> OCRResult:
        """Read one crop.

        Raises:
            ModelLoadError: The weights file is missing, is the wrong file, or
                can't be loaded.
            ProviderUnavailableError: ONNX Runtime is not installed.
        """
        self._ensure_loaded()
        block = pad(prepare(np.asarray(crop.image.convert("L"))))
        tokens, chances = self._session.run(None, {"block": block[None, None]})
        return _ocr_result(self._vocab.decode(tokens.tolist()),
                           confidence=float(np.exp(chances.mean())))


class MangaOCRProvider:
    """kha-white MangaOCR (Manga109-s pretrained), the fallback for Inksight OCR.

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
