"""Integration tests: the real anime-manga big-LaMa model on a sample page.

Uses the weights from the user's model cache and never downloads them (the
network is blocked in tests). Skips when the weights, torch, CTD's weights or
the local-only ``samples/ja/`` pages are absent, e.g. in CI.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.cropper import build_restoration_mask
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import CTDDetector
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import LaMaMangaRestorer, grow_mask
from image_translator.providers.weights import BIG_LAMA_MANGA, CTD_ONNX, is_cached
from image_translator.registry.registry import ModelRegistry

pytest.importorskip("torch")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (is_cached(BIG_LAMA_MANGA) and is_cached(CTD_ONNX)),
                       reason="LaMa or CTD weights not in the local model cache"),
]


@pytest.fixture(scope="module")
def page_and_mask(request):
    from tests.conftest import JA_SAMPLE_DIR

    pages = sorted(JA_SAMPLE_DIR.glob("*.png"))
    if not pages:
        pytest.skip("No local Japanese sample images present")
    image = Image.open(pages[0]).convert("RGB")
    regions, text_mask = CTDDetector(allow_download=False).detect_with_mask(image)
    return image, build_restoration_mask(image, regions, text_mask)


def test_real_lama_redraws_text_and_leaves_the_rest(page_and_mask):
    image, mask = page_and_mask
    restorer = LaMaMangaRestorer(allow_download=False)  # CPU
    out = np.asarray(restorer.inpaint(image, mask).convert("L"), dtype=float)
    before = np.asarray(image.convert("L"), dtype=float)
    ink = np.asarray(mask) > 0

    assert out.shape == before.shape
    assert out[ink].mean() > before[ink].mean() + 20        # dark strokes gone
    reach = restorer.mask_dilate_px + restorer.mask_blur_px + 1
    touched = grow_mask(np.asarray(mask), reach) > 0
    assert np.array_equal(out[~touched], before[~touched])  # rest untouched


def test_real_lama_pipeline_with_ctd(fake_translation, sample_image_ja, tmp_path):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "ctd", lambda c: CTDDetector(allow_download=False))
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "lama_manga",
                 lambda c: LaMaMangaRestorer(device=c.torch_device, allow_download=False))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="lama", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    events = list(orch.run(job, ModelSelection(detector="ctd", ocr="fake",
                                               restorer="lama_manga")))
    messages = [e.message for e in events]
    assert not any("unavailable" in m for m in messages)    # no fallback
    assert not any("Downloading" in m for m in messages)
    assert list(tmp_path.glob("*_translated*"))
