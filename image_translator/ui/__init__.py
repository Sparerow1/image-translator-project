"""PySide6 UI layer (imported lazily so backend stays Qt-free)."""

from __future__ import annotations

__all__ = ["MainWindow"]


def __getattr__(name: str):  # lazy import so `import image_translator.ui` is cheap
    if name == "MainWindow":
        from .main_window import MainWindow

        return MainWindow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
