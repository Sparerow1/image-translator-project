"""Service-layer glue between the UI and the Qt-free backend.

The UI imports from here (not from provider/pipeline internals) so widgets stay
decoupled from model wiring (``pyside6-ui``).
"""

from __future__ import annotations

from .pipeline_service import (
    PipelineService,
    build_translation_orchestrator,
    build_translation_provider,
)

__all__ = [
    "PipelineService",
    "build_translation_orchestrator",
    "build_translation_provider",
]
