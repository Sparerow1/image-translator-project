"""Check that an installation is complete: ``image-translator --self-check [PAGE]``.

The release package leaves out files that PyInstaller can't see are needed, and
the app hides such gaps by falling back to simpler models. This runs each part
directly and reports what is missing. Without a page it needs no network and no
downloaded models; with one, it also runs the real pipeline (which may download
models), with a stand-in for the translation.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

LIBRARIES = ("cv2", "torch", "transformers", "sentence_transformers", "manga_ocr", "chromadb",
             "onnxruntime",
             "anthropic", "openai", "ollama", "keyring")


def _check_libraries() -> str:
    for name in LIBRARIES:
        importlib.import_module(name)
    return f"{len(LIBRARIES)} libraries"


def _check_resources() -> str:
    from .models.enums import SOURCE_LANG, TargetLang
    from .translation.skills import default_skill_library

    for lang in TargetLang:
        if not default_skill_library().translate_system_prompt(SOURCE_LANG, lang).strip():
            raise RuntimeError(f"empty translation prompt for {lang.value}")
    return "translation prompts"


def _check_glossary() -> str:
    from .models.enums import TargetLang
    from .rag.workspace import DeterministicEmbeddingFunction, SeriesWorkspace

    # Chroma keeps its files open, which stops Windows from deleting them.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        SeriesWorkspace("self-check", root=Path(folder),
                        embedding_function=DeterministicEmbeddingFunction()
                        ).lookup("徹", TargetLang.EN)
    return "glossary database"


def _check_detector() -> str:
    from PIL import Image

    from .providers.detection import DetV4Detector

    if not DetV4Detector.is_installed():
        if getattr(sys, "frozen", False):
            raise RuntimeError("the Inksight 4 weights are missing from the package")
        return "Inksight 4 is not installed (optional)"
    DetV4Detector().detect(Image.new("RGB", (256, 256), "white"))
    return "Inksight 4 loads and runs"


def _check_ocr() -> str:
    from PIL import Image

    from .models.regions import RegionCrop
    from .providers.ocr import InksightOCRProvider

    if not InksightOCRProvider.is_installed():
        if getattr(sys, "frozen", False):
            raise RuntimeError("the Inksight OCR weights are missing from the package")
        return "Inksight OCR is not installed (optional)"
    InksightOCRProvider().recognize(RegionCrop(0, Image.new("RGB", (64, 96), "white")))
    return "Inksight OCR loads and runs"


def _check_window() -> str:
    from PySide6.QtWidgets import QApplication

    from .ui.fonts import install_cjk_fonts, missing_fonts_notice
    from .ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    notice = missing_fonts_notice(install_cjk_fonts(app))
    MainWindow().close()
    return notice or "window opens, Japanese and Chinese text can be shown"


def _check_page(page: Path) -> str:
    from .config import AppConfig, ModelSelection
    from .models.enums import TargetLang
    from .models.job import TranslationJob
    from .providers.detection import DetV4Detector
    from .providers.ocr import InksightOCRProvider
    from .providers.translation.fake import FakeTranslationProvider
    from .services.pipeline_service import PipelineService
    from .translation.orchestrator import TranslationOrchestrator

    models = ModelSelection(
        detector="det_v4" if DetV4Detector.is_installed() else "ctd",
        ocr="inksight_ocr" if InksightOCRProvider.is_installed() else "manga_ocr")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        service = PipelineService(AppConfig(), workspace_root=Path(folder) / "series")
        job = TranslationJob("self-check", TargetLang.EN, [page], "self-check",
                             output_dir=Path(folder))
        orchestrator = service.create_orchestrator(
            job, translation=TranslationOrchestrator(FakeTranslationProvider(target_tag="en")))
        if orchestrator.workspace is None:
            raise RuntimeError("the glossary could not be opened")
        if orchestrator.workspace.uses_offline_embeddings:
            raise RuntimeError("the glossary search model (e5) could not be loaded")
        state = orchestrator.create_state(job, models)
        events = [*orchestrator.run_pre_review(state), *orchestrator.resume_post_review(state)]
        for event in events:
            if "unavailable" in event.message:   # a model was swapped for its fallback
                raise RuntimeError(event.message)
        result = state.result
        if result is None or not result.output_paths or not result.output_paths[0].is_file():
            raise RuntimeError("no page was written")
        read = sum(bool(r.ocr.text) for r in state.pages[0].translated)
        if not read:
            raise RuntimeError("no text was read on the page")
        return f"{read} of {result.total_regions} text boxes read, page written"


def run_self_check(page: Path | None = None) -> int:
    """Run every check, print one line each, and return 0 if all passed, else 1."""
    checks: list[tuple[str, Callable[[], str]]] = [
        ("libraries", _check_libraries), ("resources", _check_resources),
        ("glossary", _check_glossary), ("detector", _check_detector), ("ocr", _check_ocr),
        ("window", _check_window)]
    if page is not None:
        checks.append(("page", lambda: _check_page(page)))
    failed = 0
    for name, check in checks:
        try:
            print(f"OK    {name}: {check()}", flush=True)
        except Exception as exc:  # noqa: BLE001 - report every broken part, then go on
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
    return 1 if failed else 0
