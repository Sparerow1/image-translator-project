"""Model registry and the default upstream registrations."""

from __future__ import annotations

from .builtin import build_default_registry
from .registry import ModelEntry, ModelFactory, ModelRegistry

__all__ = [
    "ModelEntry",
    "ModelFactory",
    "ModelRegistry",
    "build_default_registry",
]
