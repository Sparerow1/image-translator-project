"""Image Translator — Japanese manga translation desktop app package.

A PySide6 desktop application that visually translates Japanese manga into
Chinese (Simplified) or English using upstream pre-trained models. See
``PLAN.md`` for the product/architecture spec.

The package is split into Qt-free backend layers (``models``, ``compute``,
``registry``, ``providers``, ``pipeline``, ``translation``, ``rag``,
``typeset``) and a ``ui`` layer that drives them off the GUI thread. Backend
modules never import PySide6; the UI never imports model libraries directly.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
