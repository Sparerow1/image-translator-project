"""Japanese and Chinese text in the app's own window.

Qt only knows the fonts installed on this system. On Linux, and in WSL, there is
often none with Japanese or Chinese characters, and they show as squares. The
typesetter already finds such fonts elsewhere (e.g. the Windows fonts seen from
WSL), so the same fonts are loaded into Qt when it can't draw a language itself.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QTextLayout
from PySide6.QtWidgets import QApplication

from ..typeset.fonts import COVERAGE_SAMPLES, find_font

logger = logging.getLogger(__name__)

UI_LANGUAGES = {"ja": "Japanese", "zh": "Chinese"}
"""Languages the window shows besides English, in order of preference: a
character both languages share is drawn in the first one's style."""

_families: dict[str, str] = {}
"""Language -> family loaded by :func:`install_cjk_fonts`."""


def can_display(text: str, font: QFont) -> bool:
    """Whether Qt can draw all of ``text`` with ``font`` and its fallbacks."""
    layout = QTextLayout(text, font)
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    runs = layout.glyphRuns()
    return bool(runs) and all(0 not in run.glyphIndexes() for run in runs)


def install_cjk_fonts(app: QApplication, *, search_dirs: tuple[Path, ...] | None = None
                      ) -> list[str]:
    """Make the app's default font able to show Japanese and Chinese.

    Does nothing for a language Qt can already draw (normal on Windows and
    macOS). Call it before creating widgets.

    Args:
        app: The application whose font is extended.
        search_dirs: Font folders to search (None: the system folders).

    Returns:
        Names of the languages that still can't be shown.
    """
    base = app.font()
    for lang in UI_LANGUAGES:
        if can_display(COVERAGE_SAMPLES[lang], base):
            continue
        choice = find_font(lang, search_dirs=search_dirs)
        if choice is None:
            continue
        font_id = QFontDatabase.addApplicationFont(str(choice.path))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        family = next((f for f in families
                       if can_display(COVERAGE_SAMPLES[lang], QFont(f))), None)
        if family is None:
            logger.warning("Qt could not use %s for %s text", choice.path, lang)
            continue
        _families[lang] = family
        logger.info("Showing %s text with %s", UI_LANGUAGES[lang], family)
    if _families:
        app.setFont(font_for(None, base))
    return [name for lang, name in UI_LANGUAGES.items()
            if not can_display(COVERAGE_SAMPLES[lang], app.font())]


def font_for(lang: str | None, base: QFont) -> QFont:
    """``base`` with the loaded fonts as fallbacks, ``lang``'s first.

    Japanese and Chinese draw many shared characters differently, so a field
    that holds one language should prefer that language's font.
    """
    order = sorted(_families, key=lambda code: code != lang)
    loaded = [_families[code] for code in order]
    font = QFont(base)
    # A generic name ("Sans Serif") would lose to the loaded fonts, so ask Qt
    # which real family it stands for.
    own = [f for f in base.families() if f not in loaded and QFontDatabase.hasFamily(f)]
    font.setFamilies((own or [QFontInfo(base).family()]) + loaded)
    return font


def missing_fonts_notice(missing: list[str]) -> str | None:
    """A message for the user about languages that can't be shown, or None."""
    if not missing:
        return None
    return (f"No font for {' or '.join(missing)} text was found, so it will show as "
            "squares. Install one, e.g. Noto Sans CJK (Ubuntu: fonts-noto-cjk).")
