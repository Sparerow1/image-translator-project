"""Local Sakura LLM translation provider (Manga / JA default).

Sakura models are typically served behind an OpenAI-compatible endpoint
(e.g. llama.cpp / text-generation-webui). This provider reuses the ``openai``
client pointed at a local ``base_url`` — no API key required.
"""

from __future__ import annotations

import logging

from ...errors import ProviderUnavailableError, TranslationError

logger = logging.getLogger(__name__)


class SakuraProvider:
    """OpenAI-compatible client for a locally served Sakura model."""

    name = "sakura"

    def __init__(self, *, model: str = "sakura-14b", base_url: str =
                 "http://127.0.0.1:8080/v1", timeout: float = 120.0) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self._client = None

    def _ensure_client(self):  # noqa: ANN202
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderUnavailableError(
                "Sakura provider requires the 'openai' package for its "
                "OpenAI-compatible client. Install 'image-translator[cloud]'."
            ) from exc
        # Local servers ignore the key but the client requires a non-empty one.
        self._client = OpenAI(base_url=self.base_url, api_key="sk-no-key-required",
                              timeout=self.timeout, max_retries=1)
        return self._client

    def is_available(self) -> bool:
        try:
            client = self._ensure_client()
            client.models.list()
        except ProviderUnavailableError:
            return False
        except Exception:
            logger.debug("Sakura server not reachable at %s", self.base_url,
                         exc_info=True)
            return False
        return True

    def complete(self, system: str, user: str, *, temperature: float = 0.1,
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
        except Exception as exc:
            logger.debug("Sakura request failed", exc_info=True)
            raise TranslationError(f"Sakura request failed: {exc}") from exc
        return response.choices[0].message.content or ""
