"""Unit tests for config persistence and keyring storage."""

from __future__ import annotations

import json

import pytest

from image_translator import keyring_store
from image_translator.config import AppConfig, ModelSelection
from image_translator.errors import ProviderUnavailableError
from image_translator.keyring_store import (
    delete_api_key,
    get_api_key,
    has_api_key,
    set_api_key,
)
from image_translator.models.enums import TargetLang


class _Errors:
    class KeyringError(Exception):
        pass

    class NoKeyringError(KeyringError):
        pass


class _NoBackendKeyring:
    """Keyring whose backend is unavailable (every call raises NoKeyringError)."""

    errors = _Errors

    def set_password(self, *a):
        raise self.errors.NoKeyringError("no backend")

    def get_password(self, *a):
        raise self.errors.NoKeyringError("no backend")

    def delete_password(self, *a):
        raise self.errors.NoKeyringError("no backend")


def test_config_defaults_match_plan():
    cfg = AppConfig()
    assert cfg.models.detector == "ctd"
    # Our own OCR model replaced MangaOCR as the default on 2027-01-01 (D13).
    assert cfg.models.ocr == "inksight_ocr"
    # big-LaMa replaced PLAN.md's LaMa MPE default on 2026-12-14 (D3/D5).
    assert cfg.models.restorer == "lama_manga"
    assert cfg.providers.claude_model.startswith("claude")


def test_config_roundtrip(tmp_path):
    cfg = AppConfig(target_lang=TargetLang.ZH, translate_sfx=True)
    path = tmp_path / "config.json"
    cfg.save(path)
    loaded = AppConfig.load(path)
    assert loaded.target_lang is TargetLang.ZH
    assert loaded.translate_sfx is True


def test_page_review_defaults_to_auto_and_roundtrips(tmp_path):
    assert AppConfig().providers.page_review == "auto"
    cfg = AppConfig()
    cfg.providers.page_review = "on"
    path = tmp_path / "config.json"
    cfg.save(path)
    assert AppConfig.load(path).providers.page_review == "on"


def test_unknown_page_review_value_falls_back_to_auto(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"providers": {"page_review": "sometimes"}}),
                    encoding="utf-8")
    assert AppConfig.load(path).providers.page_review == "auto"


def test_config_load_missing_returns_defaults(tmp_path):
    loaded = AppConfig.load(tmp_path / "absent.json")
    assert loaded == AppConfig()


def test_legacy_config_with_manhwa_fields_loads(tmp_path):
    # A config.json written before the JA-only rescope must still load: the
    # Korean/content-type keys are ignored, ocr_manga maps to ocr, and removed
    # model ids reset to the defaults instead of failing at job start.
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "content_type": "manhwa",
        "target_lang": "zh",
        "models": {"detector": "craft", "ocr_manga": "manga_ocr",
                   "ocr_manhwa": "paddle_rec_ko", "restorer": "aot",
                   "translator_ja": "sakura_14b", "translator_ko": "qwen2.5_14b"},
    }), encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.target_lang is TargetLang.ZH
    assert loaded.models.detector == "ctd"
    assert loaded.models.ocr == "inksight_ocr"
    assert loaded.models.restorer == "lama_manga"   # aot removed -> default
    assert not hasattr(loaded, "content_type")


def test_legacy_removed_ocr_id_resets_to_default():
    models = ModelSelection.model_validate({"ocr_manga": "easyocr_ja"})
    assert models.ocr == "inksight_ocr"


def test_manga_ocr_saved_as_the_only_choice_becomes_the_new_default(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"models": {"detector": "opencv", "ocr": "manga_ocr"}}),
                    encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.models.ocr == "inksight_ocr" and loaded.models.detector == "opencv"


def test_manga_ocr_chosen_since_then_is_kept(tmp_path):
    path = tmp_path / "config.json"
    AppConfig(models=ModelSelection(ocr="manga_ocr")).save(path)
    assert AppConfig.load(path).models.ocr == "manga_ocr"


def test_keyring_set_get_delete(fake_keyring):
    assert not has_api_key("openai")
    set_api_key("openai", "sk-test-123")
    assert has_api_key("openai")
    assert get_api_key("openai") == "sk-test-123"
    delete_api_key("openai")
    assert not has_api_key("openai")


def test_get_api_key_returns_none_when_no_backend(monkeypatch):
    # Regression: opening Settings crashed when no OS keyring backend exists.
    backend = _NoBackendKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_api_key("openai") is None
    assert has_api_key("openai") is False  # must not raise


def test_get_api_key_falls_back_to_env_var(monkeypatch):
    backend = _NoBackendKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert get_api_key("openai") == "sk-from-env"
    assert has_api_key("openai") is True


def test_set_api_key_without_backend_falls_back_to_session_env(monkeypatch):
    # With no keyring backend, setting a cloud key stores it in the process
    # env for this session so translation works (not persisted to disk).
    import os

    backend = _NoBackendKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    monkeypatch.setattr(os, "environ", dict(os.environ))  # isolated, auto-restored
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    where = set_api_key("openai", "sk-session")
    assert where == "session"
    assert os.environ["OPENAI_API_KEY"] == "sk-session"
    assert get_api_key("openai") == "sk-session"
    assert has_api_key("openai") is True


def test_set_api_key_persists_to_keyring_when_available(fake_keyring):
    assert set_api_key("openai", "sk-kr") == "keyring"
    assert get_api_key("openai") == "sk-kr"


def test_set_api_key_without_backend_or_env_raises(monkeypatch):
    # A provider with no env-var fallback (e.g. a local server) and no keyring
    # backend gets a clear error rather than silently doing nothing.
    backend = _NoBackendKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    with pytest.raises(ProviderUnavailableError):
        set_api_key("sakura", "whatever")


def test_delete_api_key_without_backend_is_noop(monkeypatch):
    backend = _NoBackendKeyring()
    monkeypatch.setattr(keyring_store, "_keyring_module", lambda: backend)
    delete_api_key("openai")  # must not raise


def test_config_never_serializes_secret_fields():
    # The config schema has no field that stores a raw API key value.
    dumped = AppConfig().model_dump()
    assert "api_key" not in dumped
    assert "openai_key" not in str(dumped).lower()


def test_model_downloads_allowed_by_default_and_round_trip(tmp_path):
    assert AppConfig().allow_model_downloads is True
    path = AppConfig(allow_model_downloads=False).save(tmp_path / "config.json")
    assert AppConfig.load(path).allow_model_downloads is False


def test_config_saved_before_download_toggle_loads_with_downloads_on(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"target_lang": "en"}), encoding="utf-8")
    assert AppConfig.load(path).allow_model_downloads is True


@pytest.mark.parametrize("old_id", ["lama_mpe", "aot", "lama_large"])
def test_removed_restorer_ids_reset_to_big_lama(old_id):
    assert ModelSelection.model_validate({"restorer": old_id}).restorer == "lama_manga"


def test_opencv_inpaint_selection_is_kept():
    models = ModelSelection.model_validate({"restorer": "opencv_inpaint"})
    assert models.restorer == "opencv_inpaint"
