"""OpenAI official-API translation provider (cloud).

Reads the API key from the OS keyring (never config/logs). Request/response
bodies carrying user content are logged at DEBUG only (``python-backend``).
"""

from __future__ import annotations

import logging

from ...errors import ProviderUnavailableError, TranslationError
from ...keyring_store import get_api_key

logger = logging.getLogger(__name__)


class OpenAIProvider:
    """Chat-completion provider backed by the official OpenAI API."""

    name = "openai"

    def __init__(self, *, model: str = "gpt-4o", api_key: str | None = None,
                 timeout: float = 60.0, max_retries: int = 2) -> None:
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._explicit_key = api_key
        self._client = None

    def _api_key(self) -> str | None:
        return self._explicit_key or get_api_key("openai")

    def is_available(self) -> bool:
        try:
            import openai  # noqa: F401
        except ImportError:
            return False
        return bool(self._api_key())

    def _ensure_client(self):  # noqa: ANN202
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderUnavailableError(
                "OpenAI provider requires the 'openai' package. "
                "Install 'image-translator[cloud]'."
            ) from exc
        key = self._api_key()
        if not key:
            raise ProviderUnavailableError(
                "No OpenAI API key found in the OS keyring."
            )
        self._client = OpenAI(api_key=key, timeout=self.timeout,
                              max_retries=self.max_retries)
        return self._client

    def complete(self, system: str, user: str, *, temperature: float = 0.2,
                 json_mode: bool = False) -> str:
        client = self._ensure_client()
        kwargs: dict = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:  # openai raises many APIError subclasses
            logger.debug("OpenAI request failed", exc_info=True)
            raise TranslationError(f"OpenAI request failed: {exc}") from exc
        content = response.choices[0].message.content
        return content or ""
