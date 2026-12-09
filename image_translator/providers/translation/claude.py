"""Anthropic Claude translation provider (cloud; Sonnet default).

Reads the API key from the OS keyring. Uses the Messages API; ``json_mode``
nudges the model with an instruction since Anthropic has no strict JSON flag.
"""

from __future__ import annotations

import logging

from ...errors import ProviderUnavailableError, TranslationError
from ...keyring_store import get_api_key

logger = logging.getLogger(__name__)

_JSON_NUDGE = "\nRespond with a single valid JSON object and nothing else."


class ClaudeProvider:
    """Chat provider backed by the Anthropic Messages API."""

    name = "claude"

    def __init__(self, *, model: str = "claude-sonnet-4-6", api_key: str | None = None,
                 timeout: float = 60.0, max_retries: int = 2,
                 max_tokens: int = 1024) -> None:
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self._explicit_key = api_key
        self._client = None

    def _api_key(self) -> str | None:
        return self._explicit_key or get_api_key("claude")

    def is_available(self) -> bool:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(self._api_key())

    def _ensure_client(self):  # noqa: ANN202
        if self._client is not None:
            return self._client
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ProviderUnavailableError(
                "Claude provider requires the 'anthropic' package. "
                "Install 'image-translator[cloud]'."
            ) from exc
        key = self._api_key()
        if not key:
            raise ProviderUnavailableError(
                "No Claude API key found in the OS keyring."
            )
        self._client = Anthropic(api_key=key, timeout=self.timeout,
                                 max_retries=self.max_retries)
        return self._client

    def complete(self, system: str, user: str, *, temperature: float = 0.2,
                 json_mode: bool = False) -> str:
        client = self._ensure_client()
        if json_mode:
            system = system + _JSON_NUDGE
        try:
            message = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:
            logger.debug("Claude request failed", exc_info=True)
            raise TranslationError(f"Claude request failed: {exc}") from exc
        return "".join(
            block.text for block in message.content
            if getattr(block, "type", None) == "text"
        )
