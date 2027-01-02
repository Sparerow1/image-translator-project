"""Integration tests: graceful fallback to weightless OpenCV providers.

When the selected detector/restorer's weights or deps are missing, the
pipeline must degrade to the built-in OpenCV providers and still produce
output — not raise an error dialog (see `docs/features/pipeline-orchestration`).
Inksight OCR falls back to MangaOCR, which has no fallback: without it the job fails
with a clear error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector(), label="Basic")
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
    assert any("using Basic" in m for m in messages)
    assert any("OpenCV inpainter" in m for m in messages)
    assert list(tmp_path.glob("*_translated*"))


def test_ocr_unavailable_fails_job_with_clear_error(fake_translation, make_image,
                                                    tmp_path):
    # MangaOCR is the last OCR engine; when it is unavailable the job fails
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
    reg.register(Stage.DETECTION, "ctd", detector_factory, label="CTD")
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector(), label="Basic")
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
    assert any("CTD detector unavailable" in m for m in messages)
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
    fallback_at = next(i for i, m in enumerate(messages) if "using Basic" in m)
    assert download_at < fallback_at
    assert list(tmp_path.glob("*_translated*"))


def _lama_registry(restorer_factory) -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "fake", lambda c: FakeDetector(region_count=2))
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="あ"))
    reg.register(Stage.RESTORATION, "lama_manga", restorer_factory)
    reg.register(Stage.RESTORATION, "opencv_inpaint", lambda c: OpenCVInpaintRestorer())
    return reg


def _art_page(make_image) -> Path:
    """A page drawn over everywhere: on a flat one the restorer never needs LaMa."""
    path = make_image()
    art = np.random.default_rng(0).integers(0, 255, (300, 200, 3), dtype=np.uint8)
    Image.fromarray(art).save(path)
    return path


LAMA_MODELS = ModelSelection(detector="fake", ocr="fake", restorer="lama_manga")


def test_real_lama_with_downloads_off_falls_back_to_opencv(fake_translation, make_image,
                                                           tmp_path):
    from image_translator.providers.restoration import LaMaMangaRestorer

    reg = _lama_registry(lambda c: LaMaMangaRestorer(allow_download=False,
                                                     cache_root=tmp_path / "cache"))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    events = list(orch.run(_job(_art_page(make_image), tmp_path), LAMA_MODELS))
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
    events = list(orch.run(_job(_art_page(make_image), tmp_path), LAMA_MODELS))
    messages = [e.message for e in events]
    download_at = next(i for i, m in enumerate(messages) if "Downloading the LaMa" in m)
    fallback_at = next(i for i, m in enumerate(messages) if "OpenCV inpainter" in m)
    assert events[download_at].stage == "restore"
    assert download_at < fallback_at
    assert list(tmp_path.glob("*_translated*"))


def _det_v4_registry(tmp_path, ctd_factory) -> ModelRegistry:
    from image_translator.providers.detection import DetV4Detector

    reg = _ctd_registry(ctd_factory)
    reg.register(Stage.DETECTION, "det_v4",   # weights not in this empty cache
                 lambda c: DetV4Detector(cache_root=tmp_path / "cache"), label="Inksight 4")
    return reg


def _detect_messages(registry, fake_translation, image_paths, tmp_path) -> list[str]:
    orch = PipelineOrchestrator(registry=registry, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="v4", target_lang=TargetLang.EN, image_paths=image_paths,
                         series_slug="demo", output_dir=tmp_path)
    models = ModelSelection(detector="det_v4", ocr="fake", restorer="fake")
    return [e.message for e in orch.run(job, models)]


def test_missing_det_v4_falls_back_to_ctd_and_keeps_using_it(fake_translation, make_image,
                                                             tmp_path):
    class _CTD(FakeDetector):
        pages = 0

        def download_notice(self):
            return "Downloading the CTD text detector"

        def detect(self, image):
            self.pages += 1
            return super().detect(image)

    made = []
    reg = _det_v4_registry(tmp_path, lambda c: made.append(_CTD()) or made[-1])
    page = make_image()
    messages = _detect_messages(reg, fake_translation, [page, page], tmp_path)
    notes = [i for i, m in enumerate(messages) if "unavailable" in m]
    assert [messages[i] for i in notes] == ["Inksight 4 detector unavailable — using CTD."]
    assert messages[notes[0] + 1] == "Downloading the CTD text detector"
    assert not any("using Basic" in m for m in messages)
    assert [d.pages for d in made] == [2]   # one CTD, reused for the second page


def test_missing_det_v4_and_ctd_fall_back_to_opencv(fake_translation, make_image, tmp_path):
    reg = _det_v4_registry(tmp_path, lambda c: _UnavailableDetector())
    messages = _detect_messages(reg, fake_translation, [make_image()], tmp_path)
    notes = [m for m in messages if "unavailable" in m]
    assert notes[0].startswith("Inksight 4 detector unavailable")
    assert notes[1].startswith("CTD detector unavailable") and "using Basic" in notes[1]
    assert len(notes) == 2
    assert list(tmp_path.glob("*_translated*"))


def _inksight_events(manga_ocr, fake_translation, image_paths, tmp_path):
    """Run a job with Inksight OCR selected but its weights missing."""
    from image_translator.providers.ocr import InksightOCRProvider

    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "fake", lambda c: FakeDetector(region_count=2))
    reg.register(Stage.OCR, "inksight_ocr", label="Inksight OCR",
                 factory=lambda c: InksightOCRProvider(cache_root=tmp_path / "cache"))
    reg.register(Stage.OCR, "manga_ocr", manga_ocr, label="MangaOCR")
    reg.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="ocr", target_lang=TargetLang.EN, image_paths=image_paths,
                         series_slug="demo", output_dir=tmp_path)
    state = orch.create_state(job, ModelSelection(detector="fake", ocr="inksight_ocr",
                                                  restorer="fake"))
    return state, list(orch.run_pre_review(state))


def test_missing_inksight_ocr_falls_back_to_manga_ocr_and_keeps_using_it(
        fake_translation, make_image, tmp_path):
    made = []
    page = make_image()
    state, events = _inksight_events(
        lambda c: made.append(FakeOCRProvider(default_text="あ")) or made[-1],
        fake_translation, [page, page], tmp_path)
    notes = [(e.stage, e.message) for e in events if "unavailable" in e.message]
    assert notes == [("ocr", "Inksight OCR unavailable — using MangaOCR.")]
    assert len(made) == 1   # reused for the second page
    assert [[r.ocr.text for r in p.translated] for p in state.pages] == [["あ", "あ"]] * 2


def test_job_fails_when_inksight_ocr_and_manga_ocr_are_both_missing(
        fake_translation, make_image, tmp_path):
    with pytest.raises(PipelineError, match="manga-ocr"):
        _inksight_events(lambda c: _UnavailableOCR(), fake_translation, [make_image()], tmp_path)


def test_flat_page_is_restored_without_lama(fake_translation, make_image, tmp_path):
    from image_translator.providers.restoration import LaMaMangaRestorer

    reg = _lama_registry(lambda c: LaMaMangaRestorer(allow_download=False,
                                                     cache_root=tmp_path / "cache"))
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    events = list(orch.run(_job(make_image(), tmp_path), LAMA_MODELS))
    assert not any("unavailable" in e.message for e in events)
    assert list(tmp_path.glob("*_translated*"))
