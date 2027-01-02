"""Unit tests for compute backends and the model registry."""

from __future__ import annotations

import pytest

from image_translator.compute import CPUBackend, available_backends, backend, detect_backend
from image_translator.errors import RegistryError
from image_translator.models.enums import Stage
from image_translator.providers.detection import DetV4Detector
from image_translator.providers.ocr import InksightOCRProvider
from image_translator.registry.builtin import (
    build_default_registry,
    detector_fallbacks,
    ocr_fallbacks,
)
from image_translator.registry.registry import ModelRegistry


class FakeGPUBackend:
    name = "cuda"
    torch_device = "cuda"

    def is_available(self) -> bool:
        return True

    def to_device(self, model):
        return model


def test_cpu_backend_always_available():
    assert CPUBackend().is_available() is True


def test_detect_backend_falls_back_to_cpu_without_gpu(monkeypatch):
    # Simulate a machine with no usable GPU regardless of the local torch build.
    monkeypatch.setattr(backend, "_cuda_is_available", lambda: False)
    assert detect_backend(prefer_gpu=True).name == "cpu"


def test_detect_backend_cpu_when_gpu_not_preferred():
    assert detect_backend(prefer_gpu=False).name == "cpu"


def test_gpu_probe_does_not_leak_cuda_warning():
    # Probing GPU availability (e.g. with an old/unusable driver) must not emit
    # the noisy torch CUDA UserWarning to the user.
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detect_backend(prefer_gpu=True)
    cuda_warnings = [w for w in caught if "CUDA" in str(w.message)]
    assert cuda_warnings == []


def test_available_backends_includes_cpu():
    names = [b.name for b in available_backends()]
    assert "cpu" in names


def test_registry_duplicate_registration_raises():
    reg = ModelRegistry()
    reg.register(Stage.DETECTION, "x", lambda c: object())
    with pytest.raises(RegistryError):
        reg.register(Stage.DETECTION, "x", lambda c: object())


def test_registry_create_unknown_raises():
    reg = ModelRegistry()
    with pytest.raises(RegistryError):
        reg.create(Stage.OCR, "missing", CPUBackend())


def test_gpu_only_model_hidden_on_cpu_visible_on_gpu():
    reg = ModelRegistry()
    reg.register(Stage.RESTORATION, "gpu_model", lambda c: object(), gpu_only=True)
    assert "gpu_model" not in reg.available(Stage.RESTORATION, CPUBackend())
    assert "gpu_model" in reg.available(Stage.RESTORATION, FakeGPUBackend())


def test_gpu_only_create_on_cpu_raises():
    reg = ModelRegistry()
    reg.register(Stage.RESTORATION, "gpu_model", lambda c: object(), gpu_only=True)
    with pytest.raises(RegistryError):
        reg.create(Stage.RESTORATION, "gpu_model", CPUBackend())


def test_model_not_installed_is_hidden_but_can_be_created():
    reg = ModelRegistry()
    installed = {"value": False}
    reg.register(Stage.DETECTION, "local", lambda c: "made",
                 installed=lambda: installed["value"])
    assert reg.available(Stage.DETECTION, CPUBackend()) == []
    assert reg.create(Stage.DETECTION, "local", CPUBackend()) == "made"
    installed["value"] = True   # checked on every call, no restart needed
    assert reg.available(Stage.DETECTION, CPUBackend()) == ["local"]


@pytest.mark.parametrize(("installed", "expected"), [
    (True, ["ctd", "det_v4", "opencv"]), (False, ["ctd", "opencv"])])
def test_det_v4_is_offered_only_when_its_weights_are_there(monkeypatch, installed, expected):
    monkeypatch.setattr(DetV4Detector, "is_installed", lambda: installed)
    reg = build_default_registry()
    assert reg.available(Stage.DETECTION, CPUBackend()) == expected
    assert isinstance(reg.create(Stage.DETECTION, "det_v4", CPUBackend()), DetV4Detector)


@pytest.mark.parametrize(("model_id", "expected"), [
    ("det_v4", ("ctd", "opencv")), ("ctd", ("opencv",)), ("opencv", ())])
def test_detector_fallback_order(model_id, expected):
    assert detector_fallbacks(model_id) == expected


@pytest.mark.parametrize(("installed", "expected"), [
    (True, ["inksight_ocr", "manga_ocr"]), (False, ["manga_ocr"])])
def test_inksight_ocr_is_offered_only_when_its_weights_are_there(monkeypatch, installed,
                                                                expected):
    monkeypatch.setattr(InksightOCRProvider, "is_installed", lambda: installed)
    reg = build_default_registry()
    assert reg.available(Stage.OCR, CPUBackend()) == expected
    assert isinstance(reg.create(Stage.OCR, "inksight_ocr", CPUBackend()), InksightOCRProvider)


def test_only_inksight_ocr_has_a_fallback():
    assert ocr_fallbacks("inksight_ocr") == ("manga_ocr",)
    assert ocr_fallbacks("manga_ocr") == ()


def test_default_registry_has_japanese_manga_models_only(monkeypatch):
    monkeypatch.setattr(DetV4Detector, "is_installed", lambda: False)
    monkeypatch.setattr(InksightOCRProvider, "is_installed", lambda: False)
    reg = build_default_registry()
    cpu = CPUBackend()
    assert reg.available(Stage.DETECTION, cpu) == ["ctd", "opencv"]
    assert reg.available(Stage.OCR, cpu) == ["manga_ocr"]
    assert reg.available(Stage.RESTORATION, cpu) == ["lama_manga", "opencv_inpaint"]


def test_default_registry_resolves_plan_defaults():
    reg = build_default_registry()
    for stage, model_id in [(Stage.DETECTION, "ctd"), (Stage.OCR, "inksight_ocr"),
                            (Stage.RESTORATION, "lama_manga")]:
        assert (stage, model_id) in reg


def test_default_registry_passes_download_setting_to_ctd_per_create():
    allowed = {"value": True}
    reg = build_default_registry(allow_downloads=lambda: allowed["value"])
    assert reg.create(Stage.DETECTION, "ctd", CPUBackend()).allow_download is True
    allowed["value"] = False  # a Settings change applies to the next job
    assert reg.create(Stage.DETECTION, "ctd", CPUBackend()).allow_download is False


def test_default_registry_passes_download_setting_to_lama():
    allowed = {"value": True}
    reg = build_default_registry(allow_downloads=lambda: allowed["value"])
    assert reg.create(Stage.RESTORATION, "lama_manga", CPUBackend()).allow_download
    allowed["value"] = False
    assert not reg.create(Stage.RESTORATION, "lama_manga", CPUBackend()).allow_download
