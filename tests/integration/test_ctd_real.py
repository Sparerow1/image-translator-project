"""Integration tests: the real CTD model on real Japanese sample pages.

These use the CTD weights from the user's model cache and never download
them (the network is blocked in tests). They skip when the weights or the
local-only ``samples/ja/`` pages are absent, e.g. in CI.
"""

from __future__ import annotations

import pytest
from PIL import Image

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import Orientation, Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.cropper import CropConfig, build_ocr_crops
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import CTDDetector
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import FakeRestorer
from image_translator.providers.weights import CTD_ONNX, is_cached
from image_translator.registry.registry import ModelRegistry

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not is_cached(CTD_ONNX),
                       reason="CTD weights not in the local model cache"),
]


@pytest.fixture(scope="module")
def ctd() -> CTDDetector:
    return CTDDetector(allow_download=False)


def test_ctd_detects_text_blocks_on_sample_page(ctd, sample_image_ja):
    image = Image.open(sample_image_ja).convert("RGB")
    regions = ctd.detect(image)

    assert 1 <= len(regions) <= 40
    width, height = image.size
    for region in regions:
        assert region.confidence >= ctd.confidence_threshold
        assert 0 <= region.bbox.x and region.bbox.x2 <= width
        assert 0 <= region.bbox.y and region.bbox.y2 <= height
    # Japanese manga dialogue is mostly vertical.
    assert any(r.orientation is Orientation.VERTICAL for r in regions)
    # Tight boxes: together far less than the whole page (OpenCV covered ~59%).
    assert sum(r.bbox.area for r in regions) < 0.5 * width * height


def test_ctd_regions_feed_crop_stage(ctd, sample_image_ja):
    image = Image.open(sample_image_ja).convert("RGB")
    regions = ctd.detect(image)
    crops = build_ocr_crops(image, regions, CropConfig())
    assert {c.region_id for c in crops} == {r.id for r in regions}
    assert all(c.image.size[0] > 0 and c.image.size[1] > 0 for c in crops)


def test_pipeline_runs_with_real_ctd(fake_translation, sample_image_ja, tmp_path):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "ctd", lambda c: CTDDetector(allow_download=False))
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="ctd", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    state = orch.create_state(job, ModelSelection(detector="ctd", ocr="fake",
                                                  restorer="fake"))
    events = list(orch.run_pre_review(state))
    events += list(orch.resume_post_review(state))

    messages = [e.message for e in events]
    assert not any("OpenCV detector" in m for m in messages)   # no fallback
    assert not any("Downloading" in m for m in messages)       # already cached
    assert len(state.pages[0].translated) >= 1
    assert list(tmp_path.glob("*_translated*"))


def test_real_ctd_pixel_mask_erases_far_less_than_boxes(ctd, sample_image_ja):
    import numpy as np

    from image_translator.pipeline.cropper import build_restoration_mask

    image = Image.open(sample_image_ja).convert("RGB")
    regions, text_mask = ctd.detect_with_mask(image)
    pixel = np.asarray(build_restoration_mask(image, regions, text_mask)) > 0
    boxes = np.asarray(build_restoration_mask(image, regions)) > 0

    assert text_mask.shape == (image.height, image.width)
    assert pixel.any()
    assert not (pixel & ~boxes).any()          # never outside the boxes
    assert pixel.sum() < 0.6 * boxes.sum()     # ink, not whole boxes


def test_real_ctd_with_opencv_inpaint_clears_text(fake_translation, sample_image_ja,
                                                  tmp_path):
    import numpy as np

    from image_translator.providers.restoration import OpenCVInpaintRestorer

    class _Recording(OpenCVInpaintRestorer):
        def inpaint(self, image, mask):
            self.seen = (image, mask, super().inpaint(image, mask))
            return self.seen[2]

    restorer = _Recording()
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "ctd", lambda c: CTDDetector(allow_download=False))
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: restorer)
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="ctd-inpaint", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    state = orch.create_state(job, ModelSelection(detector="ctd", ocr="fake",
                                                  restorer="opencv_inpaint"))
    list(orch.run_pre_review(state))
    list(orch.resume_post_review(state))

    source, mask, restored = restorer.seen
    before = np.asarray(source.convert("L"), dtype=float)
    after = np.asarray(restored.convert("L"), dtype=float)
    erase = np.asarray(mask) > 0
    from image_translator.pipeline.cropper import build_restoration_mask

    cleared = orch._regions_to_clear(state.pages[0])
    box_fill = np.asarray(build_restoration_mask(source, cleared)) > 0
    assert 0 < erase.sum() < 0.6 * box_fill.sum()   # ink only, not whole boxes
    assert after[erase].mean() > before[erase].mean() + 20   # dark strokes cleared
    # Far from any erased pixel (beyond the restorer's dilation + radius),
    # the page is untouched.
    import cv2
    near = cv2.dilate(erase.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    assert np.abs(after[~near] - before[~near]).max() == 0
    assert list(tmp_path.glob("*_translated*"))
