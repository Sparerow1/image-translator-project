from __future__ import annotations

from PIL import Image

from image_translator.models.regions import RegionCrop
from image_translator.providers.ocr import FakeOCRProvider, canonicalize_ocr_punctuation


def test_canonicalize_ocr_punctuation_normalizes_common_variants() -> None:
    assert canonicalize_ocr_punctuation("〝目的〟") == '"目的"'
    assert canonicalize_ocr_punctuation("あ──!!") == "あ-!"
    assert canonicalize_ocr_punctuation("へ〜〜??") == "へ~?"


def test_fake_ocr_provider_applies_shared_punctuation_postprocess() -> None:
    provider = FakeOCRProvider(text_by_region={1: "あ──!!"})
    crop = RegionCrop(region_id=1, image=Image.new("RGB", (8, 8), "white"))

    result = provider.recognize(crop)

    assert result.text == "あ-!"
    assert result.confidence == 0.95
