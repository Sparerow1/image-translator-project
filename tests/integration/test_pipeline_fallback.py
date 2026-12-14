"""Integration tests: graceful fallback to weightless OpenCV providers.

When the selected detector/restorer's weights or deps are missing, the
pipeline must degrade to the built-in OpenCV providers and still produce
output — not raise an error dialog (see `docs/features/pipeline-orchestration`).
OCR has no fallback: an unavailable MangaOCR fails the job with a clear error.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.errors import (
    ModelLoadError,
    PipelineError,
    ProviderUnavailableError,
)
from image_translator.models.enums import Stage, TargetLang
from image_translator.models.job import TranslationJob
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import FakeDetector, OpenCVDetector
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import FakeRestorer, OpenCVInpaintRestorer
from image_translator.registry.registry import ModelRegistry

pytestmark = pytest.mark.integration


class _UnavailableDetector:
    def detect(self, image):
        raise ModelLoadError("weights not found")


class _UnavailableRestorer:
    def inpaint(self, image, mask):
        raise ModelLoadError("weights not found")


class _UnavailableOCR:
    model_id = "manga_ocr"

    def recognize(self, crop):
        raise ProviderUnavailableError("MangaOCR requires the 'manga-ocr' package")


def _registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "ctd", lambda c: _UnavailableDetector())
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector())
    reg.register(Stage.OCR, "manga_ocr", lambda c: FakeOCRProvider(default_text="あ"))
    reg.register(Stage.RESTORATION, "lama_manga", lambda c: _UnavailableRestorer())
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    return reg


def _job(image_path: Path, tmp_path: Path) -> TranslationJob:
    return TranslationJob(job_id="fb", target_lang=TargetLang.EN, image_paths=[image_path],
                          series_slug="demo", output_dir=tmp_path)


def test_pipeline_falls_back_to_opencv_and_completes(fake_translation, make_image,
                                                     tmp_path):
    orch = PipelineOrchestrator(registry=_registry(), compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = _job(make_image(), tmp_path)
    models = ModelSelection(detector="ctd", ocr="manga_ocr",
                            restorer="lama_manga")
    events = list(orch.run(job, models))
    messages = [e.message for e in events]
    assert any("OpenCV detector" in m for m in messages)
    assert any("OpenCV inpainter" in m for m in messages)
    assert list(tmp_path.glob("*_translated*"))


def test_ocr_unavailable_fails_job_with_clear_error(fake_translation, make_image,
                                                    tmp_path):
    # MangaOCR is the only OCR engine; when it is unavailable the job fails
    # with a PipelineError naming the cause, instead of a silent fallback.
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "fake", lambda c: FakeDetector(region_count=1))
    reg.register(Stage.OCR, "manga_ocr", lambda c: _UnavailableOCR())
    reg.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = _job(make_image(), tmp_path)
    models = ModelSelection(detector="fake", ocr="manga_ocr", restorer="fake")
    with pytest.raises(PipelineError, match="manga-ocr"):
        list(orch.run_pre_review(orch.create_state(job, models)))


def test_no_fallback_loop_when_opencv_itself_fails(fake_translation, make_image,
                                                   tmp_path):
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "opencv", lambda c: _UnavailableDetector())
    reg.register(Stage.OCR, "manga_ocr", lambda c: FakeOCRProvider())
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = _job(make_image(), tmp_path)
    models = ModelSelection(detector="opencv", ocr="manga_ocr",
                            restorer="opencv_inpaint")
    # The selected detector IS the fallback, so failure surfaces as PipelineError
    # rather than looping.
    with pytest.raises(PipelineError):
        list(orch.run(job, models))


def _ctd_registry(detector_factory) -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "ctd", detector_factory)
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector())
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="あ"))
    reg.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    return reg


def test_real_ctd_with_downloads_off_falls_back_to_opencv(fake_translation, make_image,
                                                          tmp_path):
    from image_translator.providers.detection import CTDDetector

    cache = tmp_path / "cache"  # empty: CTD weights not downloaded
    reg = _ctd_registry(lambda c: CTDDetector(allow_download=False, cache_root=cache))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = _job(make_image(), tmp_path)
    events = list(orch.run(job, ModelSelection(detector="ctd", ocr="fake",
                                               restorer="fake")))
    messages = [e.message for e in events]
    assert not any("Downloading" in m for m in messages)
    assert any("'ctd' detector unavailable" in m for m in messages)
    assert list(tmp_path.glob("*_translated*"))


def test_failed_ctd_download_announces_then_falls_back(fake_translation, make_image,
                                                       tmp_path):
    import urllib.error

    from image_translator.providers.detection import CTDDetector

    def offline(url):
        raise urllib.error.URLError("offline")

    reg = _ctd_registry(lambda c: CTDDetector(cache_root=tmp_path / "cache",
                                              opener=offline))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = _job(make_image(), tmp_path)
    events = list(orch.run(job, ModelSelection(detector="ctd", ocr="fake",
                                               restorer="fake")))
    messages = [e.message for e in events]
    download_at = next(i for i, m in enumerate(messages) if "Downloading the CTD" in m)
    fallback_at = next(i for i, m in enumerate(messages) if "OpenCV detector" in m)
    assert download_at < fallback_at
    assert list(tmp_path.glob("*_translated*"))


def _lama_registry(restorer_factory) -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "fake", lambda c: FakeDetector(region_count=2))
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="あ"))
    reg.register(Stage.RESTORATION, "lama_manga", restorer_factory)
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    return reg


LAMA_MODELS = ModelSelection(detector="fake", ocr="fake", restorer="lama_manga")


def test_real_lama_with_downloads_off_falls_back_to_opencv(fake_translation, make_image,
                                                           tmp_path):
    from image_translator.providers.restoration import LaMaMangaRestorer

    reg = _lama_registry(lambda c: LaMaMangaRestorer(allow_download=False,
                                                     cache_root=tmp_path / "cache"))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    events = list(orch.run(_job(make_image(), tmp_path), LAMA_MODELS))
    messages = [e.message for e in events]
    assert not any("Downloading" in m for m in messages)
    assert any("'lama_manga' restorer unavailable" in m for m in messages)
    assert list(tmp_path.glob("*_translated*"))


def test_failed_lama_download_announces_then_falls_back(fake_translation, make_image,
                                                        tmp_path):
    import urllib.error

    from image_translator.providers.restoration import LaMaMangaRestorer

    def offline(url):
        raise urllib.error.URLError("offline")

    reg = _lama_registry(lambda c: LaMaMangaRestorer(cache_root=tmp_path / "cache",
                                                     opener=offline))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    events = list(orch.run(_job(make_image(), tmp_path), LAMA_MODELS))
    messages = [e.message for e in events]
    download_at = next(i for i, m in enumerate(messages) if "Downloading the LaMa" in m)
    fallback_at = next(i for i, m in enumerate(messages) if "OpenCV inpainter" in m)
    assert events[download_at].stage == "restore"
    assert download_at < fallback_at
    assert list(tmp_path.glob("*_translated*"))
