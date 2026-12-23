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
    renders differently from the (empty) missing-glyph shape. ``vertical``
    adds vertical metrics (one em per letter), which columns need to get
    their real height.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def _make(path: Path, chars: str = TEST_CJK_CHARS + "Ag",
              family: str = "Test Sans", vertical: bool = False) -> Path:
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
        if vertical:
            builder.setupVerticalMetrics({name: (1000, 150) for name in order})
            builder.setupVerticalHeader(ascent=500, descent=-500)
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


# --- Detector training data (training/detection, D10) -----------------------

def draw_letters(gray, box, *, value=0, rows=3, cols=2):
    """Draw letter-like strokes (small bars and a cross) inside ``box``."""
    import cv2

    x0, y0, x1, y1 = box
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    for r in range(rows):
        for c in range(cols):
            cx, cy = int(x0 + cw * (c + 0.5)), int(y0 + ch * (r + 0.5))
            sx, sy = int(cw * 0.3), int(ch * 0.3)
            cv2.line(gray, (cx - sx, cy), (cx + sx, cy), value, 2)
            cv2.line(gray, (cx, cy - sy), (cx, cy + sy), value, 2)


def write_fake_manga109(root: Path, books: dict[str, list[list[tuple]]],
                        size: tuple[int, int] = (400, 200)) -> Path:
    """Write a tiny Manga109-style folder.

    ``books`` maps a title to its pages; each page is a list of
    ``(xmin, ymin, xmax, ymax, text, style)`` where ``style`` is ``"plain"``
    (dark letters on white), ``"tone"`` (letters on dense dots) or
    ``"inverted"`` (light letters on black). Images are ``size=(w, h)``
    spreads. Returns ``root``.
    """
    import cv2
    import numpy as np

    width, height = size
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "books.txt").write_text("\n".join(books) + "\n", encoding="utf-8")
    for book, pages in books.items():
        (root / "images" / book).mkdir(parents=True, exist_ok=True)
        xml = [f'<book title="{book}"><pages>']
        for index, texts in enumerate(pages):
            gray = np.full((height, width), 250, np.uint8)
            xml.append(f'<page index="{index}" width="{width}" height="{height}">')
            for n, (x0, y0, x1, y1, text, style) in enumerate(texts):
                if style == "tone":
                    gray[y0:y1:3, x0:x1:3] = 60
                    gray[y0 + 1:y1:3, x0 + 1:x1:3] = 60
                    draw_letters(gray, (x0, y0, x1, y1))
                elif style == "inverted":
                    gray[y0:y1, x0:x1] = 10
                    draw_letters(gray, (x0, y0, x1, y1), value=245)
                else:
                    draw_letters(gray, (x0, y0, x1, y1))
                xml.append(f'<text id="{index:04d}{n:02d}" xmin="{x0}" ymin="{y0}" '
                           f'xmax="{x1}" ymax="{y1}">{text}</text>')
            xml.append("</page>")
            cv2.imwrite(str(root / "images" / book / f"{index:03d}.jpg"), gray,
                        [cv2.IMWRITE_JPEG_QUALITY, 100])
        xml.append("</pages></book>")
        (root / "annotations" / f"{book}.xml").write_text("".join(xml), encoding="utf-8")
    return root


@pytest.fixture
def fake_manga109(tmp_path):
    """A 5-book fake Manga109 folder; every book has 2 spreads with text.

    Each spread has a plain box on its right page and, on its left page,
    a plain box plus one ``tone`` box (expected to fail the auto-mask check).
    """
    books = {}
    for b in range(5):
        pages = []
        for p in range(2):
            pages.append([
                (250, 40, 290, 120, f"右{b}{p}テキスト", "plain"),
                (40, 30, 80, 110, f"左{b}{p}です", "plain"),
                (100, 100, 160, 170, "トーン", "tone"),
            ])
        books[f"Book{b}"] = pages
    return write_fake_manga109(tmp_path / "Manga109", books)


@pytest.fixture
def crossing_font():
    """Factory: ``crossing_font(path)`` writes a font whose あ crosses itself."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def build(path):
        """A font whose あ is one contour that crosses itself, as in brush-like fonts."""
        names = [".notdef", "loop"]
        pen = TTGlyphPen(None)
        pen.moveTo((100, 100))
        for point in ((100, 500), (900, 500), (900, 800), (500, 800), (500, 100)):
            pen.lineTo(point)
        pen.closePath()
        builder = FontBuilder(1000, isTTF=True)
        builder.setupGlyphOrder(names)
        builder.setupCharacterMap({ord("あ"): "loop"})
        builder.setupGlyf({".notdef": TTGlyphPen(None).glyph(), "loop": pen.glyph()})
        builder.setupHorizontalMetrics({name: (1000, 0) for name in names})
        builder.setupHorizontalHeader(ascent=900, descent=-100)
        builder.setupNameTable({"familyName": "Loop", "styleName": "Regular"})
        builder.setupOS2()
        builder.setupPost()
        builder.save(str(path))
        return path

    return build
