"""Integration tests: multi-stage pipeline with fake providers."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from image_translator.config import ModelSelection
from image_translator.models.enums import (
    Orientation,
    TargetLang,
)
from image_translator.models.job import TranslationJob
from image_translator.pipeline.cropper import build_ocr_crops
from image_translator.providers.detection import FakeDetector

pytestmark = pytest.mark.integration


def _job(image_path: Path, tmp_path: Path) -> TranslationJob:
    return TranslationJob(job_id="it", target_lang=TargetLang.EN,
                          image_paths=[image_path], series_slug="demo",
                          output_dir=tmp_path)


def test_full_pipeline_writes_output(fake_orchestrator, make_image, tmp_path):
    image = make_image()
    job = _job(image, tmp_path)
    events = list(fake_orchestrator.run(job, ModelSelection(
        detector="fake", ocr="fake", restorer="fake")))
    stages = {e.stage for e in events}
    assert {"detect", "crop", "ocr", "translate", "restore", "typeset",
            "export"} <= stages
    outputs = list(tmp_path.glob("*_translated.png"))
    assert len(outputs) == 1


def test_pipeline_produces_translated_regions(fake_orchestrator, make_image, tmp_path):
    job = _job(make_image(), tmp_path)
    models = ModelSelection(detector="fake", ocr="fake",
                            restorer="fake")
    state = fake_orchestrator.create_state(job, models)
    list(fake_orchestrator.run_pre_review(state))
    translated = state.pages[0].translated
    assert len(translated) == 2
    assert all(t.translation.text.startswith("[en]") for t in translated)


def test_vertical_manga_strips_furigana_before_ocr(make_image):
    detector = FakeDetector(region_count=1, orientation=Orientation.VERTICAL,
                            with_furigana=True)
    image = Image.open(make_image())
    regions = detector.detect(image)
    assert regions[0].furigana_regions  # detector attached a furigana column
    crops = build_ocr_crops(image, regions)
    # The OCR stage only ever sees the main region, never the furigana column.
    assert len(crops) == 1
    assert all(not c.is_furigana for c in crops)


def test_pipeline_on_real_sample_image(fake_orchestrator, sample_image_ja, tmp_path):
    job = TranslationJob(job_id="real", target_lang=TargetLang.EN,
                         image_paths=[sample_image_ja], series_slug="demo",
                         output_dir=tmp_path)
    models = ModelSelection(detector="fake", ocr="fake", restorer="fake")
    list(fake_orchestrator.run(job, models))
    outputs = list(tmp_path.glob("*_translated*"))
    assert outputs and outputs[0].stat().st_size > 0


def _zh_job(image_path: Path, tmp_path: Path) -> TranslationJob:
    return TranslationJob(job_id="zh", target_lang=TargetLang.ZH,
                          image_paths=[image_path], series_slug="demo",
                          output_dir=tmp_path)


def _fake_models() -> ModelSelection:
    return ModelSelection(detector="fake", ocr="fake", restorer="fake")


def test_zh_job_without_cjk_font_warns_the_user(fake_orchestrator, make_image,
                                                tmp_path):
    state = fake_orchestrator.create_state(_zh_job(make_image(), tmp_path),
                                           _fake_models())
    list(fake_orchestrator.run_pre_review(state))
    events = list(fake_orchestrator.resume_post_review(state))

    notices = [e.message for e in events if e.stage == "typeset" and "font" in e.message]
    assert len(notices) == 1
    assert state.result.notices == notices
    assert state.result.output_paths  # the page is still exported


def test_zh_job_with_cjk_font_typesets_chinese_without_warning(
        fake_registry, font_dirs, make_font, make_image, tmp_path):
    from image_translator.compute import CPUBackend
    from image_translator.pipeline.orchestrator import PipelineOrchestrator
    from image_translator.providers.translation.fake import FakeTranslationProvider
    from image_translator.translation.orchestrator import TranslationOrchestrator

    installed, _ = font_dirs
    make_font(installed / "msyh.ttc")
    registry, _ = fake_registry
    orchestrator = PipelineOrchestrator(
        registry=registry, compute=CPUBackend(),
        translation=TranslationOrchestrator(FakeTranslationProvider(target_tag="zh")),
        workspace=None)
    job = _zh_job(make_image(color=(255, 255, 255)), tmp_path)
    state = orchestrator.create_state(job, _fake_models())
    list(orchestrator.run_pre_review(state))
    list(orchestrator.resume_post_review(state))

    assert state.result.notices == []
    assert orchestrator.typeset.resolver_for("zh").covers_target()
    output = Image.open(state.result.output_paths[0])
    assert output.convert("L").getextrema()[0] < 255  # text was drawn
