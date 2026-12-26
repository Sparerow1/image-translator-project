"""Integration tests: detect -> translate -> restore with pixel text masks.

Checks what the restore stage erases: only text ink inside regions that get
a translation (CTD-style pixel mask), whole boxes when the detector has no
mask, and nothing for regions left untranslated.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from image_translator.compute import CPUBackend
from image_translator.config import ModelSelection
from image_translator.models.enums import RegionKind, Stage, TargetLang
from image_translator.models.geometry import BBox
from image_translator.models.job import TranslationJob
from image_translator.models.regions import TextRegion, TranslationResult
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.detection import FakeDetector
from image_translator.providers.ocr import FakeOCRProvider
from image_translator.providers.restoration import FakeRestorer
from image_translator.registry.registry import ModelRegistry

pytestmark = pytest.mark.integration

PAGE = (200, 300)  # width, height (make_image default)
BOX_A = BBox(20, 20, 60, 100)
BOX_B = BBox(120, 150, 60, 100)


class _MaskingDetector:
    """Two regions plus a page ink mask (like CTD's detect_with_mask)."""

    def __init__(self, kind_b: RegionKind = RegionKind.DIALOGUE) -> None:
        self.kind_b = kind_b

    def detect(self, image):
        return self.detect_with_mask(image)[0]

    def detect_with_mask(self, image):
        regions = [TextRegion(id=0, bbox=BOX_A),
                   TextRegion(id=1, bbox=BOX_B, kind=self.kind_b)]
        ink = np.zeros((PAGE[1], PAGE[0]), dtype=np.uint8)
        ink[40:50, 40:50] = 255      # inside A
        ink[170:180, 140:150] = 255  # inside B
        ink[5:15, 150:190] = 255     # outside every region (margin note)
        return regions, ink


class _RecordingRestorer(FakeRestorer):
    def __init__(self) -> None:
        self.masks: list[np.ndarray] = []

    def inpaint(self, image, mask):
        self.masks.append(np.asarray(mask.convert("L")))
        return super().inpaint(image, mask)


def _orchestrator(detector, restorer, fake_translation) -> PipelineOrchestrator:
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "det", lambda c: detector)
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "rec", lambda c: restorer)
    return PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)


def _job(image: Path, tmp_path: Path, **kwargs) -> TranslationJob:
    return TranslationJob(job_id="mask", target_lang=TargetLang.EN, image_paths=[image],
                          series_slug="demo", output_dir=tmp_path, **kwargs)


MODELS = ModelSelection(detector="det", ocr="fake", restorer="rec")


def test_pixel_mask_erases_only_ink_in_translated_regions(fake_translation, make_image,
                                                          tmp_path):
    restorer = _RecordingRestorer()
    orch = _orchestrator(_MaskingDetector(), restorer, fake_translation)
    list(orch.run(_job(make_image(), tmp_path), MODELS))

    (mask,) = restorer.masks
    assert mask[45, 45] == 255 and mask[175, 145] == 255   # ink in A and B
    assert mask[25, 25] == 0 and mask[160, 125] == 0        # rest of boxes kept
    assert mask[10, 170] == 0                               # margin note kept
    assert np.count_nonzero(mask) == 200


def test_untranslated_sfx_is_not_erased(fake_translation, make_image, tmp_path):
    restorer = _RecordingRestorer()
    orch = _orchestrator(_MaskingDetector(kind_b=RegionKind.SFX), restorer,
                         fake_translation)
    list(orch.run(_job(make_image(), tmp_path, translate_sfx=False), MODELS))

    (mask,) = restorer.masks
    assert mask[45, 45] == 255
    assert mask[175, 145] == 0


def test_region_cleared_in_review_keeps_original_text(fake_translation, make_image,
                                                      tmp_path):
    restorer = _RecordingRestorer()
    orch = _orchestrator(_MaskingDetector(), restorer, fake_translation)
    state = orch.create_state(_job(make_image(), tmp_path), MODELS)
    list(orch.run_pre_review(state))
    page = state.pages[0]
    page.translated[1] = replace(page.translated[1], translation=TranslationResult(""))
    list(orch.resume_post_review(state))

    (mask,) = restorer.masks
    assert mask[45, 45] == 255
    assert mask[175, 145] == 0


def test_box_moved_in_review_uses_ink_under_new_box(fake_translation, make_image,
                                                    tmp_path):
    restorer = _RecordingRestorer()
    orch = _orchestrator(_MaskingDetector(), restorer, fake_translation)
    state = orch.create_state(_job(make_image(), tmp_path), MODELS)
    list(orch.run_pre_review(state))
    page = state.pages[0]
    moved = page.translated[0].region.with_bbox(BBox(140, 0, 55, 20))  # over margin note
    page.translated[0] = replace(page.translated[0], region=moved)
    list(orch.resume_post_review(state))

    (mask,) = restorer.masks
    assert mask[10, 170] == 255     # ink under the moved box
    assert mask[45, 45] == 0        # old position no longer erased


def test_detector_without_mask_erases_whole_boxes(fake_translation, make_image,
                                                  tmp_path):
    restorer = _RecordingRestorer()
    orch = _orchestrator(FakeDetector(region_count=2), restorer, fake_translation)
    state = orch.create_state(_job(make_image(), tmp_path), MODELS)
    list(orch.run_pre_review(state))
    assert state.pages[0].text_mask is None
    list(orch.resume_post_review(state))

    (mask,) = restorer.masks
    box = state.pages[0].regions[0].bbox
    assert mask[int(box.y) + 2, int(box.x) + 2] == 255
    assert mask[int(box.y2) - 2, int(box.x2) - 2] == 255


def test_ctd_failing_mid_job_keeps_earlier_masks(fake_translation, make_image, tmp_path):
    """Page 1 keeps its pixel mask; after a ModelLoadError page 2 falls back to
    the OpenCV detector, which has no mask (``text_mask is None``)."""
    from image_translator.errors import ModelLoadError
    from image_translator.providers.detection import OpenCVDetector

    class _FailsOnSecondPage(_MaskingDetector):
        calls = 0

        def detect_with_mask(self, image):
            type(self).calls += 1
            if type(self).calls > 1:
                raise ModelLoadError("weights vanished")
            return super().detect_with_mask(image)

    restorer = _RecordingRestorer()
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "det", lambda c: _FailsOnSecondPage())
    reg.register(Stage.DETECTION, "opencv", lambda c: OpenCVDetector(), label="Basic")
    reg.register(Stage.OCR, "fake", lambda c: FakeOCRProvider(default_text="テスト"))
    reg.register(Stage.RESTORATION, "rec", lambda c: restorer)
    orch = PipelineOrchestrator(registry=reg, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)
    job = TranslationJob(job_id="mid", target_lang=TargetLang.EN,
                         image_paths=[make_image("p1.png"), make_image("p2.png")],
                         series_slug="demo", output_dir=tmp_path)
    state = orch.create_state(job, MODELS)
    events = list(orch.run_pre_review(state))
    list(orch.resume_post_review(state))

    first, second = state.pages
    assert first.text_mask is not None
    assert second.text_mask is None
    assert any("using Basic" in e.message for e in events)
    assert len(restorer.masks) == 2
    assert np.count_nonzero(restorer.masks[0]) == 200   # page 1: ink only
