"""Integration tests: page-level translation inside the pipeline (step 6).

Runs detect -> crop -> OCR -> translate (-> restore -> typeset -> export) with
fake models and a scripted provider, and checks what the translate stage sends
to the model and what reaches the later stages.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from image_translator.compute.backend import CPUBackend
from image_translator.config import ModelSelection
from image_translator.errors import TranslationError
from image_translator.models.enums import RegionKind, Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import FakeDetector
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import FakeRestorer
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.rag.workspace import DeterministicEmbeddingFunction, SeriesWorkspace
from image_translator.registry.registry import ModelRegistry
from image_translator.translation.orchestrator import TranslationOrchestrator
from image_translator.translation.page import PAGE_REVIEW_TASK, PAGE_TRANSLATE_TASK

pytestmark = pytest.mark.integration

MODELS = ModelSelection(detector="fake", ocr="fake", restorer="fake")


class _SfxDetector(FakeDetector):
    """Fake detector whose last region is a sound effect."""

    def detect(self, image):
        regions = super().detect(image)
        return regions[:-1] + [replace(regions[-1], kind=RegionKind.SFX)]


def _pipeline(provider, *, texts, detector=None, workspace=None, review=False):
    registry = ModelRegistry()
    registry.register(Stage.DETECTION, "fake",
                      lambda c: detector or FakeDetector(region_count=len(texts)))
    registry.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(texts))
    registry.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    translation = TranslationOrchestrator(provider, page_review=review)
    return PipelineOrchestrator(registry=registry, compute=CPUBackend(),
                                translation=translation, workspace=workspace)


def _job(images, tmp_path, *, translate_sfx=False):
    return TranslationJob(job_id="pt", target_lang=TargetLang.EN,
                          image_paths=list(images), series_slug="demo",
                          output_dir=tmp_path, translate_sfx=translate_sfx)


def _translate_calls(provider):
    return [user for _, user, json_mode in provider.calls
            if json_mode and user.startswith(PAGE_TRANSLATE_TASK)]


def _bubble_ids(user):
    return [b["id"] for b in json.loads(user.strip().splitlines()[-1])["regions"]]


def test_one_translate_call_per_page(make_image, tmp_path):
    provider = FakeTranslationProvider(target_tag="en")
    pipeline = _pipeline(provider, texts={0: "こんにちは", 1: "世界", 2: "行くよ"})
    images = [make_image("p1.png"), make_image("p2.png")]
    state = pipeline.create_state(_job(images, tmp_path), MODELS)
    list(pipeline.run_pre_review(state))

    calls = _translate_calls(provider)
    assert len(calls) == 2  # one per page, not one per bubble
    assert len(provider.calls) == 2  # and nothing else (review off, no QA chain)
    assert all(_bubble_ids(user) == [0, 1, 2] for user in calls)
    for page in state.pages:
        assert [t.region.id for t in page.translated] == [0, 1, 2]
        assert [t.translation.text for t in page.translated] == [
            "[en] こんにちは", "[en] 世界", "[en] 行くよ"]


def test_sfx_stays_out_of_the_page_call(make_image, tmp_path):
    provider = FakeTranslationProvider(target_tag="en")
    pipeline = _pipeline(provider, texts={0: "やあ", 1: "ドン"},
                         detector=_SfxDetector(region_count=2))

    state = pipeline.create_state(_job([make_image()], tmp_path), MODELS)
    list(pipeline.run_pre_review(state))
    assert _bubble_ids(_translate_calls(provider)[0]) == [0]
    assert state.pages[0].translated[1].translation.text == ""  # SFX off

    provider = FakeTranslationProvider(target_tag="en")
    pipeline = _pipeline(provider, texts={0: "やあ", 1: "ドン"},
                         detector=_SfxDetector(region_count=2))
    state = pipeline.create_state(_job([make_image()], tmp_path, translate_sfx=True),
                                  MODELS)
    list(pipeline.run_pre_review(state))
    assert _bubble_ids(_translate_calls(provider)[0]) == [0]
    assert [json_mode for _, _, json_mode in provider.calls] == [True, False]
    assert state.pages[0].translated[1].translation.text.endswith("ドン")


def test_provider_error_flags_every_dialogue_region_and_export_still_runs(
        make_image, tmp_path):
    def responder(system, user, json_mode):
        raise TranslationError("server down")

    pipeline = _pipeline(FakeTranslationProvider(responder=responder),
                         texts={0: "やあ", 1: "世界"})
    state = pipeline.create_state(_job([make_image()], tmp_path), MODELS)
    list(pipeline.run_pre_review(state))

    translated = state.pages[0].translated
    assert all(t.needs_review for t in translated)
    assert all(t.translation.text == "" for t in translated)
    assert all("server down" in t.review_reasons[0] for t in translated)

    list(pipeline.resume_post_review(state))
    assert state.result.output_paths[0].exists()
    assert state.result.flagged_regions == 2


def test_review_flag_reaches_the_job_result(make_image, tmp_path):
    def responder(system, user, json_mode):
        if user.startswith(PAGE_REVIEW_TASK):
            return json.dumps({"pass": False, "confidence": 0.4, "issues": [
                {"region_id": 1, "type": "grammar", "detail": "tense"}]})
        bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
        return json.dumps({"regions": [
            {"id": b["id"], "translation": f"[en] {b['text']}", "confidence": 0.9}
            for b in bubbles]})

    provider = FakeTranslationProvider(responder=responder)
    pipeline = _pipeline(provider, texts={0: "やあ", 1: "世界"}, review=True)
    events = list(pipeline.run(_job([make_image()], tmp_path), MODELS))

    flagged = [e.region for e in events if e.region is not None and e.region.needs_review]
    assert [r.region.id for r in flagged] == [1]
    assert flagged[0].review_reasons == ("grammar: tense",)
    assert len(provider.calls) == 4  # translate, review, retry, re-review


def test_glossary_from_one_page_is_used_on_the_next(make_image, tmp_path):
    workspace = SeriesWorkspace("demo", embedding_function=DeterministicEmbeddingFunction(),
                                root=tmp_path / "ws")

    def responder(system, user, json_mode):
        bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
        return json.dumps({
            "regions": [{"id": b["id"], "translation": "Tanaka!"} for b in bubbles],
            "glossary": [{"source_text": "田中", "target_text": "Tanaka",
                          "entry_type": "character", "confidence": 0.95}]},
            ensure_ascii=False)

    provider = FakeTranslationProvider(responder=responder)
    pipeline = _pipeline(provider, texts={0: "田中"}, workspace=workspace)
    images = [make_image("p1.png"), make_image("p2.png")]
    state = pipeline.create_state(_job(images, tmp_path / "out"), MODELS)
    list(pipeline.run_pre_review(state))

    first, second = _translate_calls(provider)
    assert "田中 -> Tanaka" not in first
    assert "田中 -> Tanaka" in second  # written after page 1, read on page 2
    entry = workspace.lookup_exact("田中", TargetLang.EN)
    assert entry is not None and entry.first_seen == "job:pt page:0"
    assert state.pages[1].translated[0].translation.glossary_terms_used == ("Tanaka",)


def test_mid_confidence_suggestion_on_every_page_is_queued_once(make_image, tmp_path):
    workspace = SeriesWorkspace("demo", embedding_function=DeterministicEmbeddingFunction(),
                                root=tmp_path / "ws")

    def responder(system, user, json_mode):
        bubbles = json.loads(user.strip().splitlines()[-1])["regions"]
        return json.dumps({
            "regions": [{"id": b["id"], "translation": "Sato!"} for b in bubbles],
            "glossary": [{"source_text": "佐藤", "target_text": "Sato",
                          "entry_type": "character", "confidence": 0.6}]},
            ensure_ascii=False)

    pipeline = _pipeline(FakeTranslationProvider(responder=responder),
                         texts={0: "佐藤"}, workspace=workspace)
    images = [make_image(f"p{i}.png") for i in range(3)]
    state = pipeline.create_state(_job(images, tmp_path / "out"), MODELS)
    list(pipeline.run_pre_review(state))
    list(pipeline.resume_post_review(state))

    pending = workspace.pending(TargetLang.EN)
    assert [(e.source_text, e.target_text) for e in pending] == [("佐藤", "Sato")]
    assert pending[0].first_seen == "job:pt page:0"
    assert state.result.pending_glossary == 1
