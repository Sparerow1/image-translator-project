"""Assemble a :class:`PipelineOrchestrator` from app config and a job.

Centralizes provider/registry/compute/RAG wiring so the UI worker only has to
call :meth:`PipelineService.create_orchestrator`. Provider selection is
config/registry-driven, never ``if lang == 'ja'`` scattered in the pipeline
(``python-backend``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..compute.backend import ComputeBackend, detect_backend
from ..config import AppConfig
from ..models.enums import TargetLang
from ..models.job import TranslationJob
from ..pipeline.orchestrator import PipelineOrchestrator
from ..providers.translation.base import TranslationProvider
from ..providers.translation.claude import ClaudeProvider
from ..providers.translation.ollama import OllamaProvider
from ..providers.translation.openai_provider import OpenAIProvider
from ..providers.translation.sakura import SakuraProvider
from ..providers.translation.transformers_provider import TransformersProvider
from ..rag.workspace import SeriesWorkspace, list_series
from ..registry.builtin import build_default_registry
from ..registry.registry import ModelRegistry
from ..translation.orchestrator import TranslationOrchestrator

logger = logging.getLogger(__name__)


def build_translation_provider(config: AppConfig, target_lang: TargetLang
                               ) -> TranslationProvider:
    """Resolve the translation provider for a job's target language.

    ``provider="auto"`` picks a local default: Sakura for Chinese (it is a
    JA→ZH model and cannot produce English) and Ollama (a general model,
    Qwen 2.5 by default) for English. Otherwise the named provider is used.
    """
    name = config.providers.provider
    if name == "auto":
        name = "sakura" if target_lang is TargetLang.ZH else "ollama"
    if name == "sakura":
        return SakuraProvider()
    if name == "ollama":
        return OllamaProvider()
    if name == "transformers":
        return TransformersProvider()
    if name == "claude":
        return ClaudeProvider(model=config.providers.claude_model)
    if name == "openai":
        return OpenAIProvider(model=config.providers.openai_model)
    raise ValueError(f"Unknown translation provider: {name}")


def build_translation_orchestrator(config: AppConfig, target_lang: TargetLang
                                   ) -> TranslationOrchestrator:
    """Build a :class:`TranslationOrchestrator` for the configured provider.

    Cloud providers (Claude, OpenAI) use the cloud temperature, and with
    ``page_review="auto"`` they also get the page review pass; local
    providers skip it to save time.
    """
    provider = build_translation_provider(config, target_lang)
    is_cloud = config.providers.provider in {"claude", "openai"}
    temperature = (config.providers.temperature_cloud if is_cloud
                   else config.providers.temperature_local)
    return TranslationOrchestrator(provider, temperature=temperature,
                                   page_review=page_review_enabled(config))


def page_review_enabled(config: AppConfig) -> bool:
    """Resolve ``providers.page_review``: auto means on for cloud providers."""
    setting = config.providers.page_review
    if setting == "auto":
        return config.providers.provider in {"claude", "openai"}
    return setting == "on"


class PipelineService:
    """Builds orchestrators for jobs, sharing a registry and compute backend."""

    def __init__(self, config: AppConfig | None = None, *,
                 registry: ModelRegistry | None = None,
                 compute: ComputeBackend | None = None,
                 workspace_root: Path | None = None,
                 embedding_function: Any = None) -> None:
        """Create the service.

        Args:
            config: App settings; loaded from disk when None.
            registry: Model registry; the built-in one when None.
            compute: Compute backend; auto-detected when None.
            workspace_root: Folder holding the series workspaces; the user
                cache folder when None (tests pass a temp folder).
            embedding_function: Embedding for new workspaces; e5 or the
                offline fallback when None.
        """
        self.config = config or AppConfig.load()
        self._workspace_root = workspace_root
        self._embedding_function = embedding_function
        self._workspaces: dict[str, SeriesWorkspace] = {}
        self.registry = registry or build_default_registry(
            allow_downloads=lambda: self.config.allow_model_downloads)
        self.compute = compute or detect_backend(
            prefer_gpu=self.config.compute_prefer_gpu)

    def create_workspace(self, series_slug: str) -> SeriesWorkspace:
        """Open (or create) the RAG workspace for a series.

        Workspaces are cached per series, so a job and the glossary window
        share one ChromaDB client (and one embedding model) per series.

        Raises:
            ProviderUnavailableError: If ChromaDB is not installed.
        """
        if series_slug not in self._workspaces:
            self._workspaces[series_slug] = SeriesWorkspace(
                series_slug, root=self._workspace_root,
                embedding_function=self._embedding_function)
        return self._workspaces[series_slug]

    def list_series(self) -> list[str]:
        """Series that have a glossary workspace on disk, sorted by name."""
        return list_series(self._workspace_root)

    def create_orchestrator(self, job: TranslationJob, *,
                            translation: TranslationOrchestrator | None = None,
                            workspace: SeriesWorkspace | None = None,
                            ) -> PipelineOrchestrator:
        """Construct a fully wired :class:`PipelineOrchestrator` for ``job``."""
        translation = translation or build_translation_orchestrator(
            self.config, job.target_lang)
        if workspace is None:
            try:
                workspace = self.create_workspace(job.series_slug)
            except Exception:  # RAG optional — run without it if unavailable
                logger.info("RAG workspace unavailable; continuing without glossary")
                workspace = None
        return PipelineOrchestrator(
            registry=self.registry, compute=self.compute, translation=translation,
            workspace=workspace)
