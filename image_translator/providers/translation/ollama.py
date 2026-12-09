"""Local translation provider via Ollama (default model Qwen 2.5; EN default).

Talks to a local Ollama server. ``is_available`` fails fast (short timeout) so
the UI does not hang when the server is down (``python-backend`` local
providers).
"""

from __future__ import annotations

import logging

from ...errors import ProviderUnavailableError, TranslationError

logger = logging.getLogger(__name__)


class OllamaProvider:
    """Chat provider backed by a local Ollama server (default model Qwen 2.5)."""

    name = "ollama"

    def __init__(self, *, model: str = "qwen2.5:14b", host: str | None = None,
                 timeout: float = 120.0) -> None:
        self.model = model
        self.host = host
        self.timeout = timeout
        self._client = None

    def _ensure_client(self):  # noqa: ANN202
        if self._client is not None:
            return self._client
        try:
            from ollama import Client
        except ImportError as exc:
            raise ProviderUnavailableError(
                "Ollama provider requires the 'ollama' package. "
                "Install 'image-translator[local-llm]'."
            ) from exc
        self._client = Client(host=self.host, timeout=self.timeout)
        return self._client

    def is_available(self) -> bool:
        try:
            client = self._ensure_client()
            client.list()
        except ProviderUnavailableError:
            return False
        except Exception:  # network/connection errors
            logger.debug("Ollama server not reachable", exc_info=True)
            return False
        return True

    def complete(self, system: str, user: str, *, temperature: float = 0.1,
                 json_mode: bool = False) -> str:
        client = self._ensure_client()
        options = {"temperature": temperature}
        try:
            response = client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                format="json" if json_mode else None,
                options=options,
            )
        except Exception as exc:
            logger.debug("Ollama request failed", exc_info=True)
            raise TranslationError(f"Ollama request failed: {exc}") from exc
        return response["message"]["content"]
