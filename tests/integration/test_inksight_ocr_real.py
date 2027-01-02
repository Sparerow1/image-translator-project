"""Integration test: the real Inksight OCR weights on a Japanese sample page.

Skipped when the weights (not published) or ``samples/ja/`` are absent.
"""

from __future__ import annotations

import re

import pytest

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import OpenCVDetector
from image_translator.providers.ocr import InksightOCRProvider
from image_translator.providers.restoration import OpenCVInpaintRestorer
from image_translator.registry.registry import ModelRegistry

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not InksightOCRProvider.is_installed(),
                       reason="Inksight OCR weights not in the local model cache"),
]


def test_pipeline_reads_a_page_with_real_inksight_ocr(fake_translation, sample_image_ja,
                                                      tmp_path):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector())
    reg.register(Stage.OCR, "inksight_ocr", lambda c: InksightOCRProvider())
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="ocr", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    state = orch.create_state(job, ModelSelection(detector="opencv",
                                                  restorer="opencv_inpaint"))
    messages = [e.message for e in orch.run_pre_review(state)]
    messages += [e.message for e in orch.resume_post_review(state)]
    assert not any("unavailable" in m for m in messages)
    sure = [r.ocr for r in state.pages[0].translated if r.ocr.confidence > 0.9]
    assert any(len(re.findall("[ぁ-んァ-ヶ一-龠]", ocr.text)) >= 5 for ocr in sure)
    assert list(tmp_path.glob("*_translated*"))
