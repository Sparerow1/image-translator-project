"""Shared pytest fixtures for the Image Translator test suite.

Backend tests run fully offline with fakes (no model weights, no network).
UI/e2e tests use ``pytest-qt`` with the offscreen Qt platform.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from image_translator.compute import CPUBackend  # noqa: E402
from image_translator.models.enums import Stage  # noqa: E402
from image_translator.pipeline.orchestrator import PipelineOrchestrator  # noqa: E402
from image_translator.providers.detection import FakeDetector  # noqa: E402
from image_translator.providers.ocr import FakeOCRProvider  # noqa: E402
from image_translator.providers.restoration import FakeRestorer  # noqa: E402
from image_translator.providers.translation.fake import (  # noqa: E402
    FakeTranslationProvider,
)
from image_translator.registry.registry import ModelRegistry  # noqa: E402
from image_translator.translation.orchestrator import (  # noqa: E402
    TranslationOrchestrator,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JA_SAMPLE_DIR = PROJECT_ROOT / "samples" / "ja"

# Characters the generated CJK test font can draw (covers the ZH sample).
TEST_CJK_CHARS = "中文们这说你好世界"


@pytest.fixture(autouse=True)
def font_dirs(tmp_path_factory, monkeypatch):
    """Isolate font lookup from the machine's installed fonts.

    Every test starts with empty "installed" and "bundled" font folders, so
    typesetting is the same on every machine. Returns ``(installed,
    bundled)``; a test drops fonts into them (see :func:`make_font`).
    """
    from image_translator.typeset import fonts

    root = tmp_path_factory.mktemp("fonts")
    installed, bundled = root / "installed", root / "bundled"
    installed.mkdir()
    bundled.mkdir()
    monkeypatch.setattr(fonts, "system_font_dirs", lambda: [installed])
    monkeypatch.setattr(fonts, "FONTS_DIR", bundled)
    fonts.clear_font_cache()
    yield installed, bundled
    fonts.clear_font_cache()


@pytest.fixture
def make_font():
    """Factory writing a tiny TrueType font that draws only ``chars``.

    Each glyph is a filled bar of a different width, so every character
    renders differently from the (empty) missing-glyph shape.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def _make(path: Path, chars: str = TEST_CJK_CHARS + "Ag",
              family: str = "Test Sans") -> Path:
        names = {char: f"uni{ord(char):04X}" for char in dict.fromkeys(chars)}
        order = [".notdef", *names.values()]
        glyphs = {}
        for i, name in enumerate(order):
            pen = TTGlyphPen(None)
            if name != ".notdef":
                width = 100 + 40 * i
                pen.moveTo((50, 0))
                pen.lineTo((50, 700))
                pen.lineTo((50 + width, 700))
                pen.lineTo((50 + width, 0))
                pen.closePath()
            glyphs[name] = pen.glyph()
        builder = FontBuilder(1000, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap({ord(c): n for c, n in names.items()})
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: (1000, 0) for name in order})
        builder.setupHorizontalHeader(ascent=800, descent=-200)
        builder.setupNameTable({"familyName": family, "styleName": "Regular"})
        builder.setupOS2()
        builder.setupPost()
        path.parent.mkdir(parents=True, exist_ok=True)
        builder.save(str(path))
        return path

    return _make


@pytest.fixture
def make_image(tmp_path):
    """Factory creating a small RGB PNG on disk and returning its path."""

    def _make(name: str = "page.png", size: tuple[int, int] = (200, 300),
              color: tuple[int, int, int] = (240, 240, 240)) -> Path:
        path = tmp_path / name
        Image.new("RGB", size, color).save(path)
        return path

    return _make


@pytest.fixture
def sample_image_ja() -> Path:
    """A real Japanese sample page; skip if local samples are absent."""
    pages = sorted(JA_SAMPLE_DIR.glob("*.png")) + sorted(JA_SAMPLE_DIR.glob("*.jpg"))
    if not pages:
        pytest.skip("No local Japanese sample images present")
    return pages[0]


@pytest.fixture
def fake_translation() -> TranslationOrchestrator:
    """A translation orchestrator backed by the deterministic fake provider."""
    return TranslationOrchestrator(FakeTranslationProvider(target_tag="en"))


@pytest.fixture
def fake_registry():
    """A :class:`ModelRegistry` populated with fakes for every stage.

    Returns ``(registry, model_selection_kwargs)``.
    """
    registry = ModelRegistry()
    registry.register(Stage.DETECTION, "fake",
                      lambda c: FakeDetector(region_count=2))
    registry.register(Stage.OCR, "fake",
                      lambda c: FakeOCRProvider({0: "こんにちは", 1: "世界"}))
    registry.register(Stage.RESTORATION, "fake", lambda c: FakeRestorer())
    selection = {"detector": "fake", "ocr": "fake", "restorer": "fake"}
    return registry, selection


@pytest.fixture
def fake_orchestrator(fake_registry, fake_translation):
    """A :class:`PipelineOrchestrator` wired entirely from fakes (no RAG)."""
    registry, _ = fake_registry
    return PipelineOrchestrator(registry=registry, compute=CPUBackend(),
                                translation=fake_translation, workspace=None)


class _FakeKeyringErrors:  # mimic the ``keyring.errors`` namespace
    class KeyringError(Exception):
        pass

    class PasswordDeleteError(KeyringError):
        pass

    class NoKeyringError(KeyringError):
        pass


class FakeKeyring:
    """In-memory stand-in for the ``keyring`` module used in tests."""

    errors = _FakeKeyringErrors

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, name: str, value: str) -> None:
        self._store[(service, name)] = value

    def get_password(self, service: str, name: str) -> str | None:
        return self._store.get((service, name))

    def delete_password(self, service: str, name: str) -> None:
        if (service, name) not in self._store:
            raise self.errors.PasswordDeleteError()
        del self._store[(service, name)]


class NoBackendKeyring:
    """Stand-in keyring whose backend is unavailable (raises NoKeyringError)."""

    errors = _FakeKeyringErrors

    def set_password(self, service: str, name: str, value: str) -> None:
        raise self.errors.NoKeyringError("no backend")

    def get_password(self, service: str, name: str) -> str | None:
        raise self.errors.NoKeyringError("no backend")

    def delete_password(self, service: str, name: str) -> None:
        raise self.errors.NoKeyringError("no backend")


@pytest.fixture
def fake_keyring(monkeypatch):
    """Patch ``keyring_store`` to use an in-memory keyring."""
    from image_translator import keyring_store

    fake = FakeKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: fake)
    monkeypatch.setattr(keyring_store, "_keyring_required", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def _no_real_weight_downloads(monkeypatch):
    """Tests never download model weights: the real network opener raises.

    Tests that exercise downloading inject their own ``opener``. Weights that
    are already in the user's cache (e.g. CTD) can still be used by the
    integration tests that opt in.
    """
    from image_translator.providers import weights

    def _blocked(url: str):
        raise OSError(f"network disabled in tests: {url}")

    monkeypatch.setattr(weights, "_default_opener", _blocked)
