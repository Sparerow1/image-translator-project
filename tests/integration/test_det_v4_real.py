"""Integration tests: the real det-v4 weights on a Japanese sample page.

Skipped when the weights (not published) or ``samples/ja/`` are absent.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import Orientation, Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.cropper import build_restoration_mask
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import DetV4Detector, has_mask_ink
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import OpenCVInpaintRestorer
from image_translator.registry.registry import ModelRegistry

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DetV4Detector.is_installed(),
                       reason="det-v4 weights not in the local model cache"),
]


def test_real_det_v4_finds_text_and_erases_only_ink(sample_image_ja):
    image = Image.open(sample_image_ja).convert("RGB")
    regions, mask = DetV4Detector().detect_with_mask(image)
    assert 1 <= len(regions) <= 40
    assert any(r.orientation is Orientation.VERTICAL for r in regions)
    assert mask.shape == (image.height, image.width)
    assert all(has_mask_ink(r.bbox, mask) for r in regions)
    ink = np.asarray(build_restoration_mask(image, regions, mask)) > 0
    boxes = np.asarray(build_restoration_mask(image, regions)) > 0
    assert 0 < ink.sum() < 0.6 * boxes.sum()


def test_pipeline_runs_with_real_det_v4(fake_translation, sample_image_ja, tmp_path):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "det_v4", lambda c: DetV4Detector())
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="v4", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    state = orch.create_state(job, ModelSelection(detector="det_v4", ocr="fake",
                                                  restorer="opencv_inpaint"))
    messages = [e.message for e in orch.run_pre_review(state)]
    messages += [e.message for e in orch.resume_post_review(state)]
    assert not any("unavailable" in m for m in messages)
    assert state.pages[0].translated and state.pages[0].text_mask is not None
    assert list(tmp_path.glob("*_translated*"))
