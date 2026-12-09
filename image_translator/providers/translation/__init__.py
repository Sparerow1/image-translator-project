"""Translation providers (local + cloud) sharing one ``complete`` protocol."""

from __future__ import annotations

from .base import TranslationProvider
from .claude import ClaudeProvider
from .fake import FakeTranslationProvider
from .ollama import OllamaProvider
from .openai_provider import OpenAIProvider
from .sakura import SakuraProvider
from .transformers_provider import TransformersProvider

__all__ = [
    "ClaudeProvider",
    "FakeTranslationProvider",
    "OllamaProvider",
    "OpenAIProvider",
    "SakuraProvider",
    "TransformersProvider",
    "TranslationProvider",
]
