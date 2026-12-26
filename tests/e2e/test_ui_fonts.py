"""Japanese and Chinese text in the app window (not squares)."""

from __future__ import annotations

import pytest
from PySide6.QtGui import QFont, QFontDatabase, QFontInfo

from image_translator.models.regions import (
    BBox,
    OCRResult,
    TextRegion,
    TranslatedRegion,
    TranslationResult,
)
from image_translator.typeset.fonts import COVERAGE_SAMPLES
from image_translator.ui import fonts
from image_translator.ui.main_window import MainWindow
from image_translator.ui.review_panel import ReviewPanel

pytestmark = pytest.mark.e2e

JA, ZH = COVERAGE_SAMPLES["ja"], COVERAGE_SAMPLES["zh"]


@pytest.fixture
def app(qapp, monkeypatch):
    """The Qt app; its font and the loaded-font table are restored afterwards."""
    monkeypatch.setattr(fonts, "_families", {})
    before = qapp.font()
    yield qapp
    qapp.setFont(before)
    QFontDatabase.removeAllApplicationFonts()


@pytest.fixture
def bare_app(app):
    """An app whose system fonts lack Japanese and Chinese, as in WSL."""
    if fonts.can_display(JA, app.font()) or fonts.can_display(ZH, app.font()):
        pytest.skip("this system already has Japanese/Chinese fonts")
    return app


def test_can_display_spots_squares(app):
    assert fonts.can_display("Hello", app.font())
    assert not fonts.can_display("\U0010FFFD", app.font())


def test_fonts_found_outside_qt_are_loaded(bare_app, make_font, tmp_path):
    make_font(tmp_path / "meiryo.ttc", JA, family="Test JA")
    make_font(tmp_path / "msyh.ttc", ZH, family="Test ZH")
    assert fonts.install_cjk_fonts(bare_app, search_dirs=(tmp_path,)) == []
    assert fonts.can_display(JA + ZH, bare_app.font())
    own = QFontInfo(QFont()).family()
    assert bare_app.font().families() == [own, "Test JA", "Test ZH"]

    panel = ReviewPanel()
    panel.set_regions([TranslatedRegion(
        region=TextRegion(id=0, bbox=BBox(0, 0, 9, 9)), ocr=OCRResult(text=JA),
        translation=TranslationResult(text=ZH), target_lang="zh")])
    # Each field prefers its own language's shapes for shared characters.
    assert panel._ocr_edit.font().families()[-2:] == ["Test JA", "Test ZH"]
    assert panel._translation_edit.font().families()[-2:] == ["Test ZH", "Test JA"]


def test_missing_fonts_are_reported(bare_app, make_font, tmp_path):
    make_font(tmp_path / "meiryo.ttc", JA, family="Test JA 2")
    missing = fonts.install_cjk_fonts(bare_app, search_dirs=(tmp_path,))
    assert missing == ["Chinese"]
    assert "Chinese" in fonts.missing_fonts_notice(missing)
    assert fonts.missing_fonts_notice([]) is None


def test_nothing_is_loaded_when_qt_can_already_draw_the_text(app, monkeypatch):
    monkeypatch.setattr(fonts, "can_display", lambda text, font: True)
    monkeypatch.setattr(fonts, "find_font", lambda *a, **k: pytest.fail("searched"))
    before = app.font()
    assert fonts.install_cjk_fonts(app) == []
    assert app.font() == before


def test_app_start_installs_the_fonts_and_shows_the_notice(app, monkeypatch):
    from image_translator import app as app_module

    shown = []
    def install(qt_app):
        # Fields made before the fonts load would keep showing squares.
        assert not [w for w in qt_app.topLevelWidgets() if isinstance(w, MainWindow)
                    and w not in existing]
        return ["Japanese"]

    existing = app.topLevelWidgets()
    monkeypatch.setattr(fonts, "install_cjk_fonts", install)
    monkeypatch.setattr(MainWindow, "show",
                        lambda self: shown.append(self.statusBar().currentMessage()))
    monkeypatch.setattr(type(app), "exec", lambda *a: 0)
    assert app_module.run([]) == 0
    assert "Japanese" in shown[0] and "squares" in shown[0]


def test_font_for_keeps_the_base_font_first(app, monkeypatch):
    monkeypatch.setattr(fonts, "_families", {"ja": "J", "zh": "Z"})
    base = QFont("Sans Serif", 13)   # a generic name, not an installed family
    real = QFontInfo(base).family()
    font = fonts.font_for("zh", base)
    assert font.families() == [real, "Z", "J"] and font.pointSize() == 13
    assert fonts.font_for(None, font).families() == [real, "J", "Z"]
