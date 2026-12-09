"""Domain-specific exceptions raised across the backend layers.

The UI layer (``image_translator.ui``) catches these and turns them into
user-facing messages — business logic never shows a raw traceback. See
``.claude/skills/python-code-quality`` ("Error handling").
"""

from __future__ import annotations


class ImageTranslatorError(Exception):
    """Base class for all application-specific errors."""


class ModelLoadError(ImageTranslatorError):
    """A model's weights or backing library could not be loaded."""


class ProviderUnavailableError(ImageTranslatorError):
    """A provider cannot run (missing dependency, server down, no API key)."""


class RegistryError(ImageTranslatorError):
    """A model id / stage combination is unknown or cannot be created."""


class TranslationError(ImageTranslatorError):
    """A translation provider or orchestrator pass failed."""


class PipelineError(ImageTranslatorError):
    """A pipeline stage failed; surfaced to the UI as a job failure."""


class ConfigError(ImageTranslatorError):
    """Application configuration is invalid or could not be persisted."""
