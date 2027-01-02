"""Application paths and persisted settings.

Structured config lives here (JSON via :mod:`platformdirs`), not ``QSettings``
— ``QSettings`` is reserved for window geometry/recent files (``pyside6-ui``).
Secrets are never stored here; API keys go through
:mod:`image_translator.keyring_store`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from platformdirs import user_cache_dir, user_config_dir
from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import ConfigError
from .models.enums import TargetLang

logger = logging.getLogger(__name__)

APP_NAME = "image-translator"

# Resources bundled with the package (skills, model registry YAML, fonts).
RESOURCES_DIR = Path(__file__).resolve().parent / "resources"


def config_dir() -> Path:
    """Return (and create) the per-user config directory."""
    path = Path(user_config_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    """Return the per-user cache directory (model weights, RAG workspaces)."""
    return Path(user_cache_dir(APP_NAME))


def models_cache_dir() -> Path:
    """Weights cache: ``~/.cache/image-translator/models/`` (``PLAN.md``)."""
    return cache_dir() / "models"


def workspaces_dir() -> Path:
    """Per-series RAG workspaces: ``~/.cache/image-translator/workspaces/``."""
    return cache_dir() / "workspaces"


# Model ids that no longer exist (dropped in the Japanese-manga-only rescope,
# or restorers with no GPL-safe model). A config saved by an older build may
# still select one; it is reset to the stage default on load instead of
# failing at job start.
_REMOVED_MODEL_IDS: dict[str, frozenset[str]] = {
    "detector": frozenset({"paddle_det", "craft"}),
    "ocr": frozenset({"paddle_rec_ko", "paddle_rec_ja", "easyocr_ko", "easyocr_ja",
                      "mit_48px", "mit_48px_ctc"}),
    # No GPL-safe models (docs/DECISIONS.md D3); replaced by big-LaMa 2026-12-14.
    "restorer": frozenset({"lama_mpe", "aot", "lama_large"}),
}


class ModelSelection(BaseModel):
    """Per-stage model ids the user has selected (``PLAN.md`` defaults)."""

    detector: str = "ctd"
    ocr: str = "inksight_ocr"
    restorer: str = "lama_manga"

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: object) -> object:
        """Map pre-JA-only configs onto the current fields.

        ``ocr_manga`` becomes ``ocr``; Korean-only keys are dropped by
        pydantic's default ``extra="ignore"``; removed model ids fall back to
        the stage default.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "ocr" not in data and "ocr_manga" in data:
            data["ocr"] = data["ocr_manga"]
        for key, removed in _REMOVED_MODEL_IDS.items():
            if data.get(key) in removed:
                logger.info("Model '%s' is no longer available; using default %s",
                            data[key], key)
                data.pop(key)
        return data


class ProviderSettings(BaseModel):
    """Translation provider configuration (cloud model variants, temperatures)."""

    # auto = local default by target language (Sakura for ZH, Ollama for EN);
    # otherwise a provider name.
    provider: str = "auto"
    claude_model: str = "claude-sonnet-4-6"  # Sonnet default; Haiku optional
    openai_model: str = "gpt-4o"  # gpt-4o default; gpt-4o-mini optional
    temperature_local: float = 0.1
    temperature_cloud: float = 0.2
    # Page review pass after page translation: "auto" = on for cloud
    # providers (Claude/OpenAI), off for local ones; or "on" / "off".
    page_review: Literal["auto", "on", "off"] = "auto"

    @field_validator("page_review", mode="before")
    @classmethod
    def _unknown_page_review_is_auto(cls, value: object) -> object:
        """A hand-edited, unknown value falls back to "auto" instead of failing."""
        return value if value in {"auto", "on", "off"} else "auto"


def _forget_only_choice(data: dict) -> None:
    """Drop a saved MangaOCR from before there was another OCR model to choose.

    It was saved because it was the only one, so the new default applies. Files
    with a ``version`` were written since, and keep their choice.
    """
    models = data.get("models")
    if "version" not in data and isinstance(models, dict):
        for key in ("ocr", "ocr_manga"):
            if models.get(key) == "manga_ocr":
                del models[key]


class AppConfig(BaseModel):
    """Top-level persisted application settings.

    Stores *references and preferences* only — never secret values
    (``python-code-quality`` "Secrets & config").
    """

    version: int = 2
    """Format of the saved file; older files have none."""
    target_lang: TargetLang = TargetLang.EN
    models: ModelSelection = Field(default_factory=ModelSelection)
    providers: ProviderSettings = Field(default_factory=ProviderSettings)
    compute_prefer_gpu: bool = True
    review_before_render: bool = False
    translate_sfx: bool = False
    # Download upstream model weights (e.g. CTD) on first use. When False a
    # missing model falls back to the weightless OpenCV provider instead.
    allow_model_downloads: bool = True
    default_export_dir: str | None = None

    def save(self, path: Path | None = None) -> Path:
        """Persist this config as JSON. Returns the path written."""
        target = path or (config_dir() / "config.json")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Could not write config to {target}") from exc
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        """Load config from JSON, returning defaults if the file is absent."""
        source = path or (config_dir() / "config.json")
        if not source.exists():
            return cls()
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Could not read config from {source}") from exc
        if isinstance(data, dict):
            _forget_only_choice(data)
        return cls.model_validate(data)
