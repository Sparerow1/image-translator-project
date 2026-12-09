"""API-key storage via the OS keyring (``PLAN.md``: ``keyring`` only).

Keys are referenced by provider name and never written to config files or
logs. The OS keyring is the store; reads additionally fall back to a
per-provider **environment variable** (e.g. ``OPENAI_API_KEY``) so the app is
usable on headless/WSL boxes that have no keyring backend — still never a
plaintext config file.

Reads degrade gracefully: if neither a usable keyring backend nor the env var
is present, the key is simply absent (``None`` / ``False``). Writes require a
working keyring backend and otherwise raise a clear
:class:`ProviderUnavailableError` (the UI turns this into a message; we do not
silently write secrets to disk).
"""

from __future__ import annotations

import logging
import os

from .errors import ProviderUnavailableError

logger = logging.getLogger(__name__)

SERVICE_NAME = "image-translator"

# Standard environment variables read as a fallback source for cloud keys.
_PROVIDER_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}


def _keyring_module():  # noqa: ANN202 - thin lazy import wrapper
    """Return the ``keyring`` module, or ``None`` if it is not installed."""
    try:
        import keyring
    except ImportError:
        return None
    return keyring


def _keyring_required():  # noqa: ANN202
    """Return the ``keyring`` module or raise if it is not installed."""
    keyring = _keyring_module()
    if keyring is None:  # pragma: no cover - exercised via monkeypatch
        raise ProviderUnavailableError(
            "The 'keyring' package is required to store API keys. "
            "Install with: pip install 'image-translator[app]'"
        )
    return keyring


def env_var_for(provider: str) -> str | None:
    """Return the environment variable read/written for ``provider``, if any."""
    return _PROVIDER_ENV_VARS.get(provider)


def _env_key(provider: str) -> str | None:
    env_var = _PROVIDER_ENV_VARS.get(provider)
    if env_var and (value := os.environ.get(env_var)):
        return value
    return None


def set_api_key(provider: str, key: str) -> str:
    """Store ``key`` for ``provider`` (e.g. ``"claude"``, ``"openai"``).

    Stores in the OS keyring when available. When no keyring backend exists
    (common on headless/WSL), falls back to setting the provider's environment
    variable **for the current process only** — in-memory, never written to a
    plaintext config file — so translation works this session.

    Returns:
        ``"keyring"`` if persisted to the OS keyring, or ``"session"`` if stored
        only in the process environment for this run.

    Raises:
        ValueError: if ``key`` is empty.
        ProviderUnavailableError: if there is no keyring backend *and* no
            environment-variable fallback for this provider.
    """
    if not key:
        raise ValueError("API key must be non-empty")
    keyring = _keyring_module()
    if keyring is not None:
        try:
            keyring.set_password(SERVICE_NAME, provider, key)
            logger.info("Stored API key for provider %s in OS keyring", provider)
            return "keyring"
        except keyring.errors.KeyringError:
            logger.debug("No usable keyring backend; using session env var",
                         exc_info=True)
    env_var = _PROVIDER_ENV_VARS.get(provider)
    if env_var:
        os.environ[env_var] = key
        logger.info("Set %s in the session environment for provider %s "
                    "(not persisted to disk)", env_var, provider)
        return "session"
    raise ProviderUnavailableError(
        f"No OS keyring backend is available and no environment-variable "
        f"fallback exists for provider '{provider}'. Install a keyring backend "
        "(e.g. on Linux: 'pip install keyrings.alt' or a Secret Service "
        "provider) to store this key."
    )


def get_api_key(provider: str) -> str | None:
    """Return the stored key for ``provider``, or ``None`` if unset.

    Tries the OS keyring first, then the provider's environment variable.
    Never raises if the keyring backend is missing/unusable.
    """
    keyring = _keyring_module()
    if keyring is not None:
        try:
            stored = keyring.get_password(SERVICE_NAME, provider)
            if stored:
                return stored
        except keyring.errors.KeyringError:
            logger.debug("No usable keyring backend; falling back to env var",
                         exc_info=True)
    return _env_key(provider)


def delete_api_key(provider: str) -> None:
    """Remove the stored key for ``provider`` if present (no-op if unavailable)."""
    keyring = _keyring_module()
    if keyring is None:
        return
    try:
        keyring.delete_password(SERVICE_NAME, provider)
    except keyring.errors.KeyringError:
        logger.debug("No stored key to delete for provider %s", provider)


def has_api_key(provider: str) -> bool:
    """Whether a key is available for ``provider`` (keyring or env var)."""
    return bool(get_api_key(provider))
