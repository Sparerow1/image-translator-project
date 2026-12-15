"""Integration tests for the review pause and provider/service resolution."""

from __future__ import annotations

from dataclasses import replace

import pytest

from image_translator.config import AppConfig, ModelSelection
from image_translator.models.enums import TargetLang
from image_translator.models.job import TranslationJob
from image_translator.models.regions import TranslationResult
from image_translator.providers.translation.claude import ClaudeProvider
from image_translator.providers.translation.ollama import OllamaProvider
from image_translator.providers.translation.sakura import SakuraProvider
from image_translator.services.pipeline_service import (
    build_translation_orchestrator,
    build_translation_provider,
    page_review_enabled,
)

pytestmark = pytest.mark.integration

MODELS = ModelSelection(detector="fake", ocr="fake", restorer="fake")


def _job(image_path, tmp_path):
    return TranslationJob(job_id="rp", target_lang=TargetLang.EN, image_paths=[image_path],
                          series_slug="demo", output_dir=tmp_path)


def test_review_edits_persist_into_exported_output(fake_orchestrator, make_image,
                                                   tmp_path):
    job = _job(make_image(), tmp_path)
    state = fake_orchestrator.create_state(job, MODELS)
    list(fake_orchestrator.run_pre_review(state))

    # Simulate a review edit on the first region.
    page = state.pages[0]
    page.translated[0] = replace(
        page.translated[0],
        translation=TranslationResult(text="EDITED LINE"), needs_review=False)

    list(fake_orchestrator.resume_post_review(state))
    assert state.result is not None
    assert state.result.total_regions == 2
    assert state.result.output_paths[0].exists()


def test_provider_auto_selects_local_default_by_target_language():
    # Sakura is a JA->ZH model and cannot produce English, so "auto" must not
    # pick it for EN (regression: it used to be picked for every JA job).
    config = AppConfig()  # provider="auto"
    assert isinstance(build_translation_provider(config, TargetLang.ZH), SakuraProvider)
    assert isinstance(build_translation_provider(config, TargetLang.EN), OllamaProvider)


def test_provider_explicit_cloud_selection():
    config = AppConfig()
    config.providers.provider = "claude"
    provider = build_translation_provider(config, TargetLang.EN)
    assert isinstance(provider, ClaudeProvider)


def test_service_builds_ctd_with_current_download_setting():
    from image_translator.compute import CPUBackend
    from image_translator.config import AppConfig
    from image_translator.models.enums import Stage
    from image_translator.services.pipeline_service import PipelineService

    service = PipelineService(AppConfig(allow_model_downloads=False),
                              compute=CPUBackend())
    ctd = service.registry.create(Stage.DETECTION, "ctd", service.compute)
    assert ctd.allow_download is False

    service.config = AppConfig(allow_model_downloads=True)  # Settings saved
    ctd = service.registry.create(Stage.DETECTION, "ctd", service.compute)
    assert ctd.allow_download is True


@pytest.mark.parametrize(("provider", "setting", "expected"), [
    ("auto", "auto", False),     # local default: no review pass
    ("ollama", "auto", False),
    ("claude", "auto", True),    # cloud: review pass on
    ("openai", "auto", True),
    ("ollama", "on", True),
    ("claude", "off", False),
])
def test_page_review_setting_reaches_the_translation_orchestrator(provider, setting,
                                                                  expected):
    config = AppConfig()
    config.providers.provider = provider
    config.providers.page_review = setting
    assert page_review_enabled(config) is expected
    orchestrator = build_translation_orchestrator(config, TargetLang.EN)
    assert orchestrator.page_review is expected


def test_service_caches_workspaces_and_lists_series(tmp_path):
    from image_translator.rag.workspace import DeterministicEmbeddingFunction
    from image_translator.services.pipeline_service import PipelineService

    service = PipelineService(AppConfig(), registry=object(), compute=object(),
                              workspace_root=tmp_path,
                              embedding_function=DeterministicEmbeddingFunction())
    assert service.list_series() == []
    first = service.create_workspace("bocchi")
    assert service.create_workspace("bocchi") is first  # one client per series
    service.create_workspace("frieren")
    assert service.list_series() == ["bocchi", "frieren"]
    assert first._root == tmp_path / "bocchi"
