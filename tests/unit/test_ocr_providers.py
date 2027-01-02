from __future__ import annotations

import hashlib
import sys

import numpy as np
import pytest
from PIL import Image

from image_translator.errors import ModelLoadError, ProviderUnavailableError
from image_translator.models.regions import RegionCrop
from image_translator.providers.ocr import (
    FakeOCRProvider,
    InksightOCRProvider,
    canonicalize_ocr_punctuation,
)
from image_translator.providers.ocr_net import END, STRIDE, Vocab, pad
from image_translator.providers.weights import WeightSpec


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


# --- Inksight OCR (the real network: test_training_ocr_model.py, test_inksight_ocr_real.py) ---

def _crop(size=(30, 50), color="white") -> RegionCrop:
    return RegionCrop(region_id=0, image=Image.new("RGB", size, color))


class _Session:
    def __init__(self, tokens, chances):
        self.out = [np.array(tokens), np.array(chances, np.float32)]
        self.blocks = []

    def run(self, names, inputs):
        self.blocks.append(inputs["block"])
        return self.out


def test_inksight_ocr_prepares_the_crop_and_reports_its_confidence():
    vocab, provider = Vocab("あい〜"), InksightOCRProvider()
    provider._vocab = vocab
    provider._session = session = _Session([*vocab.encode("あ〜"), END], np.log([0.5, 1.0, 0.25]))
    result = provider.recognize(_crop(color="black"))
    assert result.text == "あ~"   # the shared punctuation clean-up
    assert result.confidence == pytest.approx(0.125 ** (1 / 3))
    (block,) = session.blocks   # twice the size, then white up to multiples of 16
    assert block.shape == (1, 1, 112, 64) and block.dtype == np.uint8
    assert block[0, 0, 99, 59] == 0 and block[0, 0, 100, 0] == block[0, 0, 0, 60] == 255


@pytest.mark.parametrize("size", [(1, 1), (1, 900), (900, 1), (16, 32)])
def test_pad_reaches_multiples_of_the_stride(size):
    padded = pad(np.zeros(size, np.uint8))
    assert all(0 <= new - old < STRIDE and new % STRIDE == 0
               for new, old in zip(padded.shape, size, strict=True))


def test_missing_inksight_ocr_weights_say_where_the_file_goes(tmp_path):
    assert not InksightOCRProvider.is_installed(tmp_path)
    with pytest.raises(ModelLoadError, match="inksight-ocr-1.onnx"):
        InksightOCRProvider(cache_root=tmp_path).recognize(_crop())


def test_file_onnx_runtime_cannot_load_is_a_model_load_error(tmp_path):
    body = b"not an onnx model"
    provider = InksightOCRProvider(cache_root=tmp_path)
    provider.weights = WeightSpec("X", "x.onnx", "ocr", "", hashlib.sha256(body).hexdigest(),
                                  len(body))
    (tmp_path / "ocr").mkdir()
    (tmp_path / "ocr/x.onnx").write_bytes(body)
    with pytest.raises(ModelLoadError, match="Could not load Inksight OCR"):
        provider.recognize(_crop())


def test_inksight_ocr_without_onnx_runtime_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ProviderUnavailableError, match="onnxruntime"):
        InksightOCRProvider(cache_root=tmp_path).recognize(_crop())
