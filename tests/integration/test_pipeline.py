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
