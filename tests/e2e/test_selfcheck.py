"""``image-translator --self-check``: the check the release package runs on itself."""

from __future__ import annotations

import sys

import pytest

from image_translator import __main__ as entry
from image_translator import selfcheck

pytestmark = pytest.mark.e2e


@pytest.fixture
def no_libraries(monkeypatch):
    """Skip the slow library imports; the package build runs the full check."""
    monkeypatch.setattr(selfcheck, "LIBRARIES", ("json",))


def test_self_check_passes_and_opens_the_window(qapp, monkeypatch, capsys, no_libraries):
    font = qapp.font()
    monkeypatch.setattr(sys, "argv", ["image-translator", "--self-check"])
    try:
        assert entry.main() == 0
    finally:
        qapp.setFont(font)
    out = capsys.readouterr().out
    assert [line.split()[:2] for line in out.splitlines() if line.startswith("OK")] == [
        ["OK", f"{name}:"] for name in ("libraries", "resources", "glossary", "detector",
                                        "window")]


def test_every_broken_part_is_reported(qapp, monkeypatch, capsys):
    monkeypatch.setattr(selfcheck, "LIBRARIES", ("not_a_library",))
    monkeypatch.setattr(selfcheck, "_check_window", lambda: 1 / 0)
    assert selfcheck.run_self_check() == 1
    out = capsys.readouterr().out
    assert "FAIL  libraries: ModuleNotFoundError" in out
    assert "FAIL  window: ZeroDivisionError" in out and "OK    resources" in out


def test_page_check_fails_when_a_fallback_model_was_used(monkeypatch, tmp_path, sample_image_ja,
                                                         fake_embeddings):
    from image_translator.errors import ModelLoadError
    from image_translator.providers.detection import CTDDetector, DetV4Detector

    def broken(self, image):
        raise ModelLoadError("no weights")

    for detector in (DetV4Detector, CTDDetector):
        monkeypatch.setattr(detector, "detect_with_mask", broken)
    with pytest.raises(RuntimeError, match="unavailable"):
        selfcheck._check_page(sample_image_ja)


@pytest.fixture
def fake_embeddings(monkeypatch):
    """A quick stand-in for the e5 model that does not count as the offline fallback."""
    from image_translator.providers.ocr import FakeOCRProvider
    from image_translator.rag import workspace
    from image_translator.registry import builtin

    offline = workspace.DeterministicEmbeddingFunction

    class Quick(offline):
        pass

    monkeypatch.setattr(workspace.SeriesWorkspace, "uses_offline_embeddings", False)
    monkeypatch.setattr(workspace, "_build_embedding_function", Quick)
    monkeypatch.setattr(builtin, "MangaOCRProvider",
                        lambda **kw: FakeOCRProvider(default_text="テスト"))


def test_app_without_a_console_gets_output_streams(monkeypatch):
    """A windowed Windows app has no stdout/stderr; libraries crash writing to None."""
    monkeypatch.setattr(sys, "argv", ["image-translator", "--self-check"])
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(selfcheck, "run_self_check",
                        lambda page: sys.stderr.write("x") and sys.stdout.write("x") and 0)
    assert entry.main() == 0
