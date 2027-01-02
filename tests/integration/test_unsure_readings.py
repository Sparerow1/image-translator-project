"""Integration tests: readings the OCR was unsure of are flagged for review."""

from __future__ import annotations

import pytest

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import RegionKind, Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.models.regions import OCRResult
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import FakeDetector
from image_translator.providers.restoration import FakeRestorer
from image_translator.registry.registry import ModelRegistry

pytestmark = pytest.mark.integration


class _OCR:
    def __init__(self, confidences):
        self.confidences = confidences

    def recognize(self, crop):
        return OCRResult(text="テスト", confidence=self.confidences[crop.region_id])


class _SfxDetector(FakeDetector):
    def detect(self, image):
        return [region.with_kind(RegionKind.SFX) for region in super().detect(image)]


def _run(confidences, translation, page, out, *, detector=FakeDetector, translate_sfx=False):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "fake", lambda c: detector(region_count=len(confidences)))
    reg.register(Stage.OCR, "fake", lambda c: _OCR(confidences))
    reg.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(), translation=translation,
                                workspace=None)
    job = TranslationJob(job_id="u", target_lang=TargetLang.EN, image_paths=[page],
                         series_slug="demo", output_dir=out, translate_sfx=translate_sfx)
    state = orch.create_state(job, ModelSelection(detector="fake", ocr="fake",
                                                  restorer="fake"))
    list(orch.run_pre_review(state))
    list(orch.resume_post_review(state))
    return state


def test_only_unsure_readings_are_flagged_and_still_translated(fake_translation, make_image,
                                                               tmp_path):
    state = _run([0.71, 0.9, 1.0], fake_translation, make_image(), tmp_path)
    regions = state.pages[0].translated
    assert [r.needs_review for r in regions] == [True, False, False]
    assert regions[0].review_reasons == ("unsure_reading: 71% sure of the Japanese text",)
    assert all(r.translation.text for r in regions)
    assert state.result.flagged_regions == 1


def test_a_failed_translation_keeps_its_own_reason(make_image, tmp_path):
    from image_translator.errors import TranslationError
    from image_translator.providers.translation.fake import FakeTranslationProvider
    from image_translator.translation.orchestrator import TranslationOrchestrator

    def server_down(system, user, json_mode):
        raise TranslationError("server down")

    translation = TranslationOrchestrator(FakeTranslationProvider(responder=server_down))
    state = _run([0.5], translation, make_image(), tmp_path)
    first, second = state.pages[0].translated[0].review_reasons
    assert "server down" in first and second.startswith("unsure_reading: 50%")


@pytest.mark.parametrize("translate_sfx", [True, False])
def test_sound_effects_are_flagged_only_if_they_are_translated(fake_translation, make_image,
                                                               tmp_path, translate_sfx):
    state = _run([0.5], fake_translation, make_image(), tmp_path, detector=_SfxDetector,
                 translate_sfx=translate_sfx)
    assert state.pages[0].translated[0].needs_review is translate_sfx
