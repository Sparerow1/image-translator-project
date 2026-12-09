"""Unit tests for PipelineOrchestrator helper logic."""

from __future__ import annotations

from image_translator.compute import CPUBackend
from image_translator.pipeline.cropper import CropConfig
from image_translator.pipeline.orchestrator import PipelineOrchestrator
from image_translator.providers.translation.fake import FakeTranslationProvider
from image_translator.registry.registry import ModelRegistry
from image_translator.translation.orchestrator import TranslationOrchestrator


def _orchestrator() -> PipelineOrchestrator:
    return PipelineOrchestrator(
        registry=ModelRegistry(), compute=CPUBackend(),
        translation=TranslationOrchestrator(FakeTranslationProvider()),
        workspace=None, crop_config=CropConfig(vertical_rotate=True))


class _VerticalNativeOCR:
    handles_vertical = True


class _HorizontalOnlyOCR:
    pass


def test_crop_rotation_disabled_for_vertical_native_ocr():
    # MangaOCR-style engines read vertical text natively -> no pre-rotation.
    cfg = _orchestrator()._crop_config_for(_VerticalNativeOCR())
    assert cfg.vertical_rotate is False


def test_crop_rotation_kept_for_horizontal_only_ocr():
    cfg = _orchestrator()._crop_config_for(_HorizontalOnlyOCR())
    assert cfg.vertical_rotate is True
