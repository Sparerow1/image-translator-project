"""QApplication setup and entry point.

Importing this module pulls in PySide6, so it is kept out of the backend import
path; ``__main__`` calls :func:`run` only when launching the GUI.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def run(argv: list[str] | None = None) -> int:
    """Launch the desktop app. Returns the Qt exit code."""
    from PySide6.QtWidgets import QApplication

    from .ui.fonts import install_cjk_fonts, missing_fonts_notice
    from .ui.main_window import MainWindow

    logging.basicConfig(level=logging.INFO)
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Image Translator")
    notice = missing_fonts_notice(install_cjk_fonts(app))
    window = MainWindow()
    if notice:
        logger.warning(notice)
        window.statusBar().showMessage(notice)
    window.show()
    return app.exec()
